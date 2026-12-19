"""End-to-end vision training on CPU with small real models (downloaded once, then cached)."""

import json
import shutil
from pathlib import Path

import pytest

from byollm_trainer.events import ListSink
from byollm_trainer.spec import JobSpec
from byollm_trainer.train import run
from byollm_trainer.vision_train import classification_metrics

EXAMPLES = Path(__file__).parents[1] / "examples"
CLS_MODEL = "facebook/dinov2-small"
VLM_MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"


def _spec(tmp_path, task, model, data, **over):
    src = tmp_path / data
    shutil.copy(EXAMPLES / data, src)
    d = {"job_id": "t", "task": task, "base_model": model, "method": "lora",
         "dataset": {"uri": str(src), "eval_split": 0.15},
         "lora": {"r": 8, "alpha": 16},
         "train": {"max_steps": 4, "batch_size": 4, "grad_accum": 1, "lr": 1e-3, "logging_steps": 1,
                   "gradient_checkpointing": False},
         "eval": {"every_steps": 2},
         "output": {"uri": str(tmp_path / "out")}}
    for k, v in over.items():
        d[k] = {**d[k], **v} if isinstance(v, dict) else v
    return JobSpec.model_validate(d)


def test_image_classification_lora_cpu(tmp_path):
    sink = ListSink()
    summary = run(_spec(tmp_path, "image_cls", CLS_MODEL, "shapes_cls.zip"), sink)
    types = [e["type"] for e in sink.events]
    assert types[-1] == "status" and sink.events[-1]["state"] == "succeeded"
    assert any(e["type"] == "metric" and "images_per_s" in e for e in sink.events)
    final = [e for e in sink.events if e["type"] == "eval" and e.get("final")][-1]
    assert 0.0 <= final["accuracy"] <= 1.0
    cm = summary["confusion_matrix"]
    assert cm["labels"] == ["circle", "square", "triangle"] and sum(map(sum, cm["matrix"])) == 12
    adapter = Path(summary["artifacts"]["adapter"])
    assert (adapter / "adapter_model.safetensors").exists()
    assert (adapter / "preprocessor_config.json").exists()
    assert json.loads((adapter / "adapter_config.json").read_text())["modules_to_save"]  # trained head saved
    assert summary["tokens_seen"] is None and summary["task"] == "image_cls"
    assert summary["labels"] == ["circle", "square", "triangle"]

    from byollm_trainer.vision_infer import Classifier

    clf = Classifier(CLS_MODEL, str(adapter))
    img = next((tmp_path / "shapes_cls.zip.extracted").rglob("*.png"))
    preds = clf.predict(img, top_k=3)["predictions"]
    assert sorted(p["label"] for p in preds) == ["circle", "square", "triangle"]
    assert abs(sum(p["score"] for p in preds) - 1.0) < 1e-3


def test_vlm_lora_cpu(tmp_path):
    sink = ListSink()
    spec = _spec(tmp_path, "vlm_sft", VLM_MODEL, "shapes_vlm.zip",
                 train={"max_steps": 2, "batch_size": 2}, dataset={"image_size": 512, "max_seq_len": 256})
    summary = run(spec, sink)
    assert sink.events[-1]["state"] == "succeeded"
    data = [e for e in sink.events if e["type"] == "report"][-1]["data"]
    assert data["task"] == "vlm_sft" and data["token_stats"]["max"] <= 256
    assert summary["eval_loss"] is not None and summary["tokens_seen"] > 0
    adapter = Path(summary["artifacts"]["adapter"])
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    assert cfg["exclude_modules"]  # vision tower left frozen
    assert (adapter / "processor_config.json").exists() or (adapter / "preprocessor_config.json").exists()

    from byollm_trainer.vision_infer import VisionChat

    chat = VisionChat(VLM_MODEL, str(adapter), image_size=512)
    img = next((tmp_path / "shapes_vlm.zip.extracted").rglob("*.png"))
    q = [{"role": "user", "content": "What shape is this and what colour is it?"}]
    tuned, base = chat.answer(img, q, "tuned", 12), chat.answer(img, q, "base", 12)
    assert tuned["text"] and base["text"] and tuned["variant"] == "tuned"


def test_vlm_labels_cover_only_the_answer(tmp_path):
    from transformers import AutoProcessor

    from byollm_trainer.vision_data import prepare_images
    from byollm_trainer.vision_train import configure_vlm_processor, encode_vlm

    shutil.copy(EXAMPLES / "shapes_vlm.zip", tmp_path / "v.zip")
    train, _, _ = prepare_images(str(tmp_path / "v.zip"), eval_split=0)
    proc = AutoProcessor.from_pretrained(VLM_MODEL)
    configure_vlm_processor(proc, 512)
    f = encode_vlm(proc, train[0], 512)
    learned = proc.tokenizer.decode([t for t in f["labels"] if t != -100])
    assert learned.strip().startswith(train[0].messages[-1]["content"])  # "A red circle." (+ end token)
    assert "What shape" not in learned
    assert encode_vlm(proc, train[0], 40).startswith("too long")


def test_classification_metrics():
    m = classification_metrics([0, 0, 1, 1, 2], [0, 1, 1, 1, 0], {0: "a", 1: "b", 2: "c"})
    assert m["eval_accuracy"] == 0.6
    assert m["confusion_matrix"]["matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 0]]
    assert m["per_class"]["c"]["recall"] == 0.0


def test_qlora_image_cls_rejected(tmp_path):
    with pytest.raises(ValueError, match="QLoRA"):
        _spec(tmp_path, "image_cls", CLS_MODEL, "shapes_cls.zip", method="qlora")


def test_fp16_heads_are_upcast_for_mixed_precision():
    """Regression (T4 run): a classifier head loaded in fp16 must be trained in fp32."""
    import torch
    from peft import get_peft_model
    from transformers import AutoModelForImageClassification

    from byollm_trainer.train import lora_config, upcast_trainable

    m = AutoModelForImageClassification.from_pretrained(CLS_MODEL, num_labels=3, dtype=torch.float16)
    from byollm_trainer.spec import LoraSpec

    class S:  # the two fields lora_config reads
        lora = LoraSpec(r=4, alpha=8)
    pm = get_peft_model(m, lora_config(S, task_type=None, exclude=["classifier"], modules_to_save=["classifier"]))
    assert any(p.requires_grad and p.dtype == torch.float16 for p in pm.parameters())
    assert upcast_trainable(pm) > 0
    assert all(p.dtype == torch.float32 for p in pm.parameters() if p.requires_grad)
    assert any(p.dtype == torch.float16 for p in pm.parameters() if not p.requires_grad)  # base stays fp16
