"""Run one fine-tuning job from a JobSpec, streaming events to a sink."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .data import DataError, Report, prepare
from .events import Emitter, Sink
from .spec import JobSpec
from .tokenization import PadCollator, encode_all, summarize_token_stats

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


class JobError(Exception):
    """A failure with a plain-English explanation for the user."""


@dataclass
class Bundle:
    """Everything task-specific that the shared training loop needs."""

    model: Any
    savers: list[Any]                       # tokenizer / processor saved next to the weights
    train: list[Any]
    eval: list[Any]
    collator: Callable
    report: Report
    unit: str = "tokens"                    # what throughput is counted in: tokens or images
    compute_metrics: Callable | None = None
    final_metrics: Callable | None = None   # trainer -> dict; default is eval loss + perplexity
    extra: dict[str, Any] = field(default_factory=dict)


def _explain(e: BaseException) -> str:
    text = f"{type(e).__name__}: {e}"
    low = text.lower()
    if "out of memory" in low or "outofmemory" in low:
        return ("The GPU ran out of memory. Try QLoRA, a smaller batch size (raise grad_accum to "
                "compensate), a shorter max_seq_len, or a GPU with more memory.")
    if "gated repo" in low or "401" in low or "403" in low or "access to model" in low:
        return ("The model is gated or private. Accept its license on huggingface.co and add a "
                "Hugging Face token in Settings.")
    if "trust_remote_code" in low:
        return ("This model needs custom code from its repository. Enable 'trust remote code' only "
                "if you trust the model's authors.")
    if "bitsandbytes" in low:
        return "QLoRA needs an NVIDIA GPU with bitsandbytes installed. Use LoRA on CPU / non-NVIDIA hardware."
    return text


def _pick_precision(requested: str, cuda: bool) -> str:
    import torch

    if requested != "auto":
        if requested in ("bf16", "fp16") and not cuda:
            return "fp32"
        return requested
    if not cuda:
        return "fp32"
    # Native bf16 needs compute capability >= 8 (Ampere+: A10G, L4, A100, H100). Older GPUs
    # such as the T4 report bf16 as "supported" but only emulate it slowly, so use fp16 there.
    major, _ = torch.cuda.get_device_capability(0)
    return "bf16" if major >= 8 else "fp16"


def run(spec: JobSpec, sink: Sink) -> dict[str, Any]:
    em = Emitter(sink)
    started = time.time()
    out = Path(spec.output.uri)
    try:
        summary = _run(spec, em, out, started)
    except DataError as e:
        if e.report is not None:
            em.report("data", e.report.to_dict())
        em.status("failed", error=str(e), kind="data")
        raise
    except Exception as e:  # noqa: BLE001
        em.status("failed", error=_explain(e), kind="runtime", raw=f"{type(e).__name__}: {e}")
        raise
    em.status("succeeded", summary=summary)
    return summary


def _run(spec: JobSpec, em: Emitter, out: Path, started: float) -> dict[str, Any]:
    import torch
    import transformers
    from transformers import AutoTokenizer, PrinterCallback, ProgressCallback, Trainer, TrainingArguments

    transformers.logging.set_verbosity_warning()
    out.mkdir(parents=True, exist_ok=True)
    (out / "jobspec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")

    cuda = torch.cuda.is_available()
    precision = _pick_precision(spec.train.precision, cuda)
    if spec.method == "qlora" and not cuda:
        raise JobError("QLoRA needs an NVIDIA GPU. Choose LoRA to train on this machine, or a cloud GPU backend.")
    em.log(f"device={'cuda:' + torch.cuda.get_device_name(0) if cuda else 'cpu'} precision={precision} method={spec.method}")

    if spec.task == "text_sft":
        bundle = _build_text(spec, em, precision, cuda)
    else:
        from . import vision_train

        build = vision_train.build_cls if spec.task == "image_cls" else vision_train.build_vlm
        bundle = build(spec, em, precision, cuda)
    _write_json(out / "data_report.json", bundle.report.to_dict())
    model = bundle.model
    if precision == "fp16":
        upcast_trainable(model)
    trainable, total = _param_counts(model)
    em.log(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")
    use_ckpt = spec.train.gradient_checkpointing and spec.task != "image_cls"  # small encoders: not worth it
    if use_ckpt and spec.task == "vlm_sft" and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=spec.train.epochs,
        max_steps=spec.train.max_steps,
        per_device_train_batch_size=spec.train.batch_size,
        per_device_eval_batch_size=spec.train.batch_size,
        gradient_accumulation_steps=spec.train.grad_accum,
        learning_rate=spec.train.lr,
        lr_scheduler_type=spec.train.scheduler,
        warmup_steps=spec.train.warmup_ratio,  # float in [0,1) = ratio in transformers 5
        weight_decay=spec.train.weight_decay,
        logging_steps=spec.train.logging_steps,
        logging_first_step=True,
        eval_strategy="steps" if bundle.eval else "no",
        eval_steps=spec.eval.every_steps,
        save_strategy="no",
        report_to=[],
        bf16=precision == "bf16",
        fp16=precision == "fp16",
        use_cpu=not cuda,
        seed=spec.train.seed,
        **_checkpointing_args(use_ckpt),
        remove_unused_columns=False,
        dataloader_pin_memory=cuda,
        include_num_input_tokens_seen="non_padding" if bundle.unit == "tokens" else "no",
        disable_tqdm=True,
        optim="paged_adamw_8bit" if spec.method == "qlora" else "adamw_torch",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=bundle.train,
        eval_dataset=bundle.eval or None,
        data_collator=bundle.collator,
        compute_metrics=bundle.compute_metrics,
        callbacks=[events_cb := _EventCallback(em, cuda, bundle.unit,
                                               spec.train.batch_size * spec.train.grad_accum)],
    )
    for cb in (PrinterCallback, ProgressCallback):  # they print to stdout, which carries only events
        trainer.remove_callback(cb)

    em.status("training")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    result = trainer.train()

    eval_metrics: dict[str, Any] = {}
    if bundle.eval:
        em.status("evaluating")
        if bundle.final_metrics is not None:
            eval_metrics = bundle.final_metrics(trainer)
            em.eval(step=trainer.state.global_step, final=True, loss=eval_metrics.get("eval_loss"),
                    accuracy=eval_metrics.get("eval_accuracy"), macro_f1=eval_metrics.get("eval_macro_f1"))
        else:
            if events_cb.last_eval is not None and events_cb.last_eval[0] == trainer.state.global_step:
                eval_metrics = {"eval_loss": events_cb.last_eval[1]}  # already evaluated at the last step
            else:
                eval_metrics = trainer.evaluate()
            eval_metrics["eval_perplexity"] = _ppl(eval_metrics.get("eval_loss"))
            em.eval(step=trainer.state.global_step, final=True, loss=eval_metrics["eval_loss"],
                    perplexity=eval_metrics["eval_perplexity"])

    if spec.eval.generate_samples and spec.task == "text_sft" and bundle.extra.get("eval_examples"):
        gen = generation_eval(model, bundle.extra["tokenizer"], bundle.extra["eval_examples"],
                              spec.eval.generate_samples, spec.eval.max_new_tokens, cuda)
        eval_metrics.update(gen)
        _write_json(out / "generations.json", gen.pop("generations"))
        em.eval(step=trainer.state.global_step, final=True, exact_match=gen["exact_match"],
                generated=gen["generated"])

    em.status("saving")
    artifacts = _save(spec, model, bundle.savers, out, em) if spec.output.save_model else {}

    summary = {
        "train_loss": result.training_loss,
        "eval_loss": eval_metrics.get("eval_loss"),
        "eval_perplexity": eval_metrics.get("eval_perplexity"),
        **{k: eval_metrics[k] for k in ("eval_accuracy", "eval_macro_f1", "confusion_matrix", "per_class",
                                        "exact_match", "generated", "gen_seconds") if k in eval_metrics},
        "task": spec.task,
        **({"labels": list(bundle.extra["labels"].values())} if "labels" in bundle.extra else {}),
        "steps": trainer.state.global_step,
        "tokens_seen": int(trainer.state.num_input_tokens_seen or 0) if bundle.unit == "tokens" else None,
        "train_runtime_s": round(result.metrics.get("train_runtime", 0.0), 2),
        "wall_s": round(time.time() - started, 2),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None,
        "trainable_params": trainable,
        "total_params": total,
        "precision": precision,
        "device": torch.cuda.get_device_name(0) if cuda else "cpu",
        "artifacts": artifacts,
    }
    _write_json(out / "summary.json", summary)
    return summary


def upcast_trainable(model) -> int:
    """fp16 mixed precision needs fp32 trainable weights (the gradient scaler refuses fp16 gradients).
    The frozen base can stay fp16; only adapters and fully trained heads are upcast. Returns how many."""
    import torch

    n = 0
    for p in model.parameters():
        if p.requires_grad and p.dtype in (torch.float16, torch.bfloat16):
            p.data = p.data.float()
            n += 1
    return n


def _norm(text: str) -> str:
    return " ".join(text.strip().rstrip(";").split()).lower()


def generation_eval(model, tok, examples, n: int, max_new_tokens: int, cuda: bool) -> dict[str, Any]:
    """Greedy answers for held-out rows vs their reference: exact match after normalising spaces/case."""
    import torch

    from .tokenization import ChatRenderer

    rows = [ex for ex in examples if ex.messages and ex.messages[-1]["role"] == "assistant"][:n]
    if not rows:
        return {"exact_match": None, "generated": 0, "generations": []}
    renderer = ChatRenderer(tok)
    side, tok.padding_side = tok.padding_side, "left"
    was_training = model.training
    model.eval()
    out, hits, t0 = [], 0, time.time()
    try:
        for i in range(0, len(rows), 16):
            batch = rows[i:i + 16]
            prompts = [renderer.render(ex.messages[:-1], add_generation_prompt=True) for ex in batch]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=not renderer.has_template)
            if cuda:
                enc = enc.to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                                     pad_token_id=tok.pad_token_id)
            for ex, ids in zip(batch, gen[:, enc["input_ids"].shape[1]:]):
                pred = tok.decode(ids, skip_special_tokens=True)
                ref = ex.messages[-1]["content"]
                ok = _norm(pred) == _norm(ref)
                hits += ok
                out.append({"row": ex.row, "prediction": pred.strip(), "reference": ref, "match": ok})
    finally:
        tok.padding_side = side
        model.train(was_training)
    return {"exact_match": round(hits / len(rows), 4), "generated": len(rows),
            "gen_seconds": round(time.time() - t0, 1), "generations": out}


def _checkpointing_args(enabled: bool) -> dict[str, Any]:
    """transformers 5 renamed gradient_checkpointing -> activation_checkpointing; support both."""
    import inspect

    from transformers import TrainingArguments

    params = inspect.signature(TrainingArguments.__init__).parameters
    name = "activation_checkpointing" if "activation_checkpointing" in params else "gradient_checkpointing"
    return {name: enabled, f"{name}_kwargs": {"use_reentrant": False}}


def _build_text(spec: JobSpec, em: Emitter, precision: str, cuda: bool) -> Bundle:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ds = spec.dataset
    train_ex, eval_ex, report = prepare(  # validated before any model download
        ds.uri, ds.format, ds.column_map, ds.system_prompt, ds.eval_split, spec.train.seed
    )
    em.status("loading_model", model=spec.base_model)
    tok = AutoTokenizer.from_pretrained(spec.base_model, trust_remote_code=spec.trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    train_feats = encode_all(train_ex, tok, ds.max_seq_len, report)
    eval_feats = encode_all(eval_ex, tok, ds.max_seq_len, report)
    summarize_token_stats(report)
    report.train_rows, report.eval_rows = len(train_feats), len(eval_feats)
    if len(train_feats) < 1:
        report.errors.append("No training rows left after tokenization.")
        raise DataError(report.errors[-1], report)
    em.report("data", report.to_dict())

    kwargs: dict[str, Any] = {"dtype": dtype_for(precision, spec.method), "trust_remote_code": spec.trust_remote_code}
    if spec.method == "qlora":
        kwargs["quantization_config"] = quant_config(precision)
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(spec.base_model, **kwargs)
    model.config.use_cache = False
    if spec.method != "full":
        from peft import get_peft_model, prepare_model_for_kbit_training

        if spec.method == "qlora":
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=spec.train.gradient_checkpointing,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        model = get_peft_model(model, lora_config(spec, task_type="CAUSAL_LM"))
    return Bundle(model=model, savers=[tok], train=train_feats, eval=eval_feats,
                  collator=PadCollator(tok.pad_token_id), report=report,
                  extra={"eval_examples": eval_ex, "tokenizer": tok})


def dtype_for(precision: str, method: str):
    import torch

    if method == "full" and precision == "fp16":
        return torch.float32  # fp16 AMP needs fp32 master weights
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]


def quant_config(precision: str, skip: list[str] | None = None):
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype={"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision, torch.float32),
        llm_int8_skip_modules=skip,
    )


def lora_config(spec: JobSpec, task_type: str | None, exclude: Any = None, modules_to_save: list[str] | None = None):
    from peft import LoraConfig

    return LoraConfig(
        r=spec.lora.r,
        lora_alpha=spec.lora.alpha,
        lora_dropout=spec.lora.dropout,
        target_modules=spec.lora.target_modules,
        exclude_modules=exclude or None,
        modules_to_save=modules_to_save or None,
        bias="none",
        task_type=task_type,
    )


def _save(spec: JobSpec, model, savers: list[Any], out: Path, em: Emitter) -> dict[str, str]:
    def save_aux(path: Path) -> None:
        for obj in savers:
            obj.save_pretrained(path)

    artifacts: dict[str, str] = {}
    if spec.method == "full":
        path = out / "model"
        model.save_pretrained(path)
        save_aux(path)
        artifacts["model"] = path.as_posix()
        em.artifact("model", path.as_posix())
    else:
        path = out / "adapter"
        model.save_pretrained(path)
        save_aux(path)
        artifacts["adapter"] = path.as_posix()
        em.artifact("adapter", path.as_posix())
        if spec.output.save_merged:
            if spec.method == "qlora":
                em.log("Merging a QLoRA adapter needs the full-precision base model; use Export (M2).", "warning")
            else:
                merged_path = out / "merged"
                merged = model.merge_and_unload()
                merged.save_pretrained(merged_path)
                save_aux(merged_path)
                artifacts["merged"] = merged_path.as_posix()
                em.artifact("merged", merged_path.as_posix())
    if spec.output.push_to_hub:
        em.log("push_to_hub is handled by the app's Export step (M2); skipped here.", "warning")
    return artifacts


def _param_counts(model) -> tuple[int, int]:
    if hasattr(model, "get_nb_trainable_parameters"):
        return model.get_nb_trainable_parameters()
    total = sum(p.numel() for p in model.parameters())
    return sum(p.numel() for p in model.parameters() if p.requires_grad), total


def _ppl(loss: float | None) -> float | None:
    if loss is None:
        return None
    return round(math.exp(min(loss, 50)), 4)


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def _make_callback_base():
    from transformers import TrainerCallback

    return TrainerCallback


class _EventCallback(_make_callback_base()):
    """Translates Trainer logs into metric / eval events."""

    def __init__(self, em: Emitter, cuda: bool, unit: str = "tokens", samples_per_step: int = 1):
        self.em = em
        self.cuda = cuda
        self.unit = unit
        self.samples_per_step = samples_per_step
        self.t0 = time.time()
        self.last_eval: tuple[int, float] | None = None

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        import torch

        if "eval_loss" in logs:
            self.last_eval = (state.global_step, logs["eval_loss"])
            if "eval_accuracy" in logs:
                self.em.eval(step=state.global_step, loss=logs["eval_loss"], accuracy=logs["eval_accuracy"])
            else:
                self.em.eval(step=state.global_step, loss=logs["eval_loss"], perplexity=_ppl(logs["eval_loss"]))
            return
        if "loss" not in logs:
            return
        elapsed = max(time.time() - self.t0, 1e-6)
        tokens = int(state.num_input_tokens_seen or 0)
        if self.unit == "images":
            images = state.global_step * self.samples_per_step
            self.em.metric(step=state.global_step, total_steps=state.max_steps, epoch=round(state.epoch or 0, 4),
                           loss=logs["loss"], lr=logs.get("learning_rate"), grad_norm=logs.get("grad_norm"),
                           images_seen=images, images_per_s=round(images / elapsed, 2),
                           gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if self.cuda else None)
            return
        self.em.metric(
            step=state.global_step,
            total_steps=state.max_steps,
            epoch=round(state.epoch or 0, 4),
            loss=logs["loss"],
            lr=logs.get("learning_rate"),
            grad_norm=logs.get("grad_norm"),
            tokens_seen=tokens,
            tokens_per_s=round(tokens / elapsed, 1),
            gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if self.cuda else None,
        )
