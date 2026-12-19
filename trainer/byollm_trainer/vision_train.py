"""Task builders for image classification (image_cls) and vision-language SFT (vlm_sft).

Each builder validates the data, loads the processor and model, and returns a Bundle that the
shared training loop in train.py runs. Images are decoded lazily in the collator, so memory
does not grow with dataset size.
"""

from __future__ import annotations

from typing import Any

from .data import DataError
from .events import Emitter
from .spec import JobSpec
from .train import Bundle, JobError, dtype_for, lora_config, quant_config
from .vision_data import ImageExample, label_maps, prepare_images

# LoRA on the language model only: vision towers and projectors are kept frozen (standard practice,
# much cheaper, and avoids hurting the pretrained image features).
VLM_EXCLUDE = r".*(vision|visual|connector|projector|multi_modal|image_newline|mm_).*"
CLS_HEAD_NAMES = ("classifier", "head", "fc", "score")


def _rgb(path):
    from PIL import Image

    with Image.open(path) as im:
        return im.convert("RGB")


# =========================================================================== image classification


def build_cls(spec: JobSpec, em: Emitter, precision: str, cuda: bool) -> Bundle:
    import torch
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    ds = spec.dataset
    train_ex, eval_ex, report = prepare_images(ds.uri, "image_cls", ds.eval_split, spec.train.seed)
    id2label, label2id = label_maps(train_ex + eval_ex)
    em.report("data", report.to_dict())

    em.status("loading_model", model=spec.base_model)
    proc = AutoImageProcessor.from_pretrained(spec.base_model, trust_remote_code=spec.trust_remote_code)
    model = AutoModelForImageClassification.from_pretrained(
        spec.base_model, num_labels=len(id2label), id2label=id2label, label2id=label2id,
        ignore_mismatched_sizes=True,  # replace any pretrained head (e.g. ImageNet's 1000 classes)
        dtype=dtype_for(precision, spec.method), trust_remote_code=spec.trust_remote_code,
    )
    if spec.method == "lora":
        from peft import get_peft_model

        heads = [n for n, _ in model.named_children() if n in CLS_HEAD_NAMES]
        cfg = lora_config(spec, task_type=None, exclude=heads, modules_to_save=heads)
        model = get_peft_model(model, cfg)

    def collate(batch: list[ImageExample]) -> dict[str, Any]:
        px = proc(images=[_rgb(e.image) for e in batch], return_tensors="pt")["pixel_values"]
        return {"pixel_values": px, "labels": torch.tensor([label2id[e.label] for e in batch])}

    def final_metrics(trainer) -> dict[str, Any]:
        if not eval_ex:
            return {}
        out = trainer.predict(eval_ex)
        preds = out.predictions.argmax(-1).tolist()
        gold = out.label_ids.tolist()
        return {"eval_loss": float(out.metrics["test_loss"]), **classification_metrics(gold, preds, id2label)}

    return Bundle(model=model, savers=[proc], train=train_ex, eval=eval_ex, collator=collate, report=report,
                  final_metrics=final_metrics, compute_metrics=_accuracy, unit="images",
                  extra={"labels": id2label})


def _accuracy(p) -> dict[str, float]:
    preds = p.predictions.argmax(-1)
    return {"accuracy": float((preds == p.label_ids).mean())}


def classification_metrics(gold: list[int], preds: list[int], id2label: dict[int, str]) -> dict[str, Any]:
    n = len(id2label)
    cm = [[0] * n for _ in range(n)]
    for g, p in zip(gold, preds):
        cm[g][p] += 1
    f1s = []
    per_class = {}
    for i in range(n):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(n)) - tp
        fn = sum(cm[i]) - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
        per_class[id2label[i]] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
                                  "support": sum(cm[i])}
    acc = sum(cm[i][i] for i in range(n)) / max(1, len(gold))
    return {"eval_accuracy": round(acc, 4), "eval_macro_f1": round(sum(f1s) / n, 4),
            "confusion_matrix": {"labels": [id2label[i] for i in range(n)], "matrix": cm},
            "per_class": per_class}


# =========================================================================== vision-language SFT


def configure_vlm_processor(proc, longest_edge: int) -> None:
    """One fixed-size image per example: predictable memory, and the same setting at inference."""
    ip = getattr(proc, "image_processor", None)
    if ip is None:
        return
    if hasattr(ip, "do_image_splitting"):        # Idefics3 / SmolVLM
        ip.do_image_splitting = False
        ip.size = {"longest_edge": longest_edge}
    elif hasattr(ip, "max_pixels"):              # Qwen2-VL family
        ip.max_pixels = longest_edge * longest_edge
        ip.min_pixels = min(getattr(ip, "min_pixels", 0) or 0, ip.max_pixels)


def _vlm_messages(messages: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Plain messages -> processor chat format, with the image in the first user turn."""
    out, placed = [], False
    for m in messages:
        content: list[dict[str, Any]] = []
        if m["role"] == "user" and not placed:
            content.append({"type": "image"})
            placed = True
        content.append({"type": "text", "text": m["content"]})
        out.append({"role": m["role"], "content": content})
    return out


def _process(proc, text: str, image) -> dict[str, Any]:
    try:
        return proc(text=[text], images=[[image]], return_tensors="pt")
    except (ValueError, TypeError):
        return proc(text=[text], images=[image], return_tensors="pt")  # processors that want a flat list


def encode_vlm(proc, ex: ImageExample, max_len: int) -> dict[str, Any] | str:
    """input_ids + labels (assistant tokens only). Returns a reason string if the row can't be used."""
    msgs = _vlm_messages(ex.messages)
    img = _rgb(ex.image)
    full = proc.apply_chat_template(msgs, tokenize=False)
    ids = _process(proc, full, img)["input_ids"][0].tolist()
    if len(ids) > max_len:
        return f"too long: {len(ids)} tokens including the image (max_seq_len is {max_len})"
    labels = [-100] * len(ids)
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        start = len(_process(proc, proc.apply_chat_template(msgs[:i], tokenize=False, add_generation_prompt=True),
                             img)["input_ids"][0])
        end = len(_process(proc, proc.apply_chat_template(msgs[: i + 1], tokenize=False), img)["input_ids"][0])
        labels[start:end] = ids[start:end]
    if all(x == -100 for x in labels):
        return "no assistant tokens to learn from"
    return {"input_ids": ids, "labels": labels, "image": ex.image}


def build_vlm(spec: JobSpec, em: Emitter, precision: str, cuda: bool) -> Bundle:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    ds = spec.dataset
    train_ex, eval_ex, report = prepare_images(ds.uri, "vlm_sft", ds.eval_split, spec.train.seed, ds.system_prompt)

    em.status("loading_model", model=spec.base_model)
    proc = AutoProcessor.from_pretrained(spec.base_model, trust_remote_code=spec.trust_remote_code)
    configure_vlm_processor(proc, ds.image_size)
    tok = proc.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def encode(examples: list[ImageExample]) -> list[dict[str, Any]]:
        feats = []
        for ex in examples:
            r = encode_vlm(proc, ex, ds.max_seq_len)
            if isinstance(r, str):
                report.drop(ex.row, r)
            else:
                feats.append(r)
        return feats

    train_feats, eval_feats = encode(train_ex), encode(eval_ex)
    lens = sorted(len(f["input_ids"]) for f in train_feats + eval_feats)
    if lens:
        report.token_stats = {"min": lens[0], "median": lens[len(lens) // 2], "max": lens[-1],
                              "max_seq_len": ds.max_seq_len, "truncated": 0, "note": "includes image tokens"}
    report.usable_rows = len(train_feats) + len(eval_feats)
    report.train_rows, report.eval_rows = len(train_feats), len(eval_feats)
    if not train_feats:
        report.errors.append("No usable training rows (all were too long or had no assistant reply). "
                             "Raise max_seq_len or lower the image size.")
        raise DataError(report.errors[-1], report)
    em.report("data", report.to_dict())

    kwargs: dict[str, Any] = {"dtype": dtype_for(precision, spec.method), "trust_remote_code": spec.trust_remote_code}
    if spec.method == "qlora":
        kwargs["quantization_config"] = quant_config(precision, skip=["vision", "visual", "connector", "projector"])
        kwargs["device_map"] = {"": 0}
    model = AutoModelForImageTextToText.from_pretrained(spec.base_model, **kwargs)
    model.config.use_cache = False
    if spec.method in ("lora", "qlora"):
        from peft import get_peft_model, prepare_model_for_kbit_training

        if spec.method == "qlora":
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=spec.train.gradient_checkpointing,
                gradient_checkpointing_kwargs={"use_reentrant": False})
        model = get_peft_model(model, lora_config(spec, task_type="CAUSAL_LM", exclude=VLM_EXCLUDE))
    else:  # full fine-tune: still keep the vision tower frozen
        for n, p in model.named_parameters():
            if any(k in n for k in ("vision", "visual", "connector", "projector")):
                p.requires_grad = False

    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        width = max(len(f["input_ids"]) for f in batch)
        ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), width), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for i, f in enumerate(batch):
            n = len(f["input_ids"])
            ids[i, :n] = torch.tensor(f["input_ids"])
            labels[i, :n] = torch.tensor(f["labels"])
            mask[i, :n] = 1
        images = [_rgb(f["image"]) for f in batch]
        try:
            pix = proc.image_processor([[im] for im in images], return_tensors="pt")
        except (ValueError, TypeError):
            pix = proc.image_processor(images, return_tensors="pt")
        return {"input_ids": ids, "attention_mask": mask, "labels": labels, **dict(pix)}

    return Bundle(model=model, savers=[proc], train=train_feats, eval=eval_feats, collator=collate,
                  report=report, unit="tokens")

