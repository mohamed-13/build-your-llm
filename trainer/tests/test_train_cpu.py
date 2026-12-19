"""End-to-end LoRA run on CPU with a tiny model. Marked slow (~1 min, downloads ~270 MB once)."""

import json
from pathlib import Path

import pytest

from byollm_trainer.events import ListSink
from byollm_trainer.spec import JobSpec
from byollm_trainer.train import run

EXAMPLES = Path(__file__).parent.parent / "examples"
MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def make_spec(tmp_path, **over):
    base = {
        "job_id": "t",
        "base_model": MODEL,
        "method": "lora",
        "dataset": {"uri": str(EXAMPLES / "nl2mongo_chat.jsonl"), "eval_split": 0.2, "max_seq_len": 192},
        "lora": {"r": 4, "alpha": 8},
        "train": {"max_steps": 3, "batch_size": 2, "grad_accum": 1, "logging_steps": 1,
                  "gradient_checkpointing": False},
        "eval": {"every_steps": 3},
        "output": {"uri": str(tmp_path / "run")},
    }
    base.update(over)
    return JobSpec.model_validate(base)


@pytest.mark.slow
def test_lora_cpu_end_to_end(tmp_path):
    sink = ListSink()
    summary = run(make_spec(tmp_path), sink)

    states = [e["state"] for e in sink.events if e["type"] == "status"]
    assert states == ["loading_model", "training", "evaluating", "saving", "succeeded"]
    metrics = [e for e in sink.events if e["type"] == "metric"]
    assert [m["step"] for m in metrics] == [1, 2, 3] and all(m["loss"] > 0 for m in metrics)
    assert sum(1 for e in sink.events if e["type"] == "eval" and e.get("final")) == 1

    out = tmp_path / "run"
    assert (out / "adapter" / "adapter_config.json").exists()
    assert (out / "adapter" / "adapter_model.safetensors").exists()
    assert json.loads((out / "summary.json").read_text())["steps"] == 3
    assert json.loads((out / "data_report.json").read_text())["format"] == "chat"
    assert 0 < summary["trainable_params"] < summary["total_params"] * 0.05


def test_qlora_without_gpu_fails_with_clear_message(tmp_path):
    import torch

    if torch.cuda.is_available():
        pytest.skip("machine has a GPU")
    sink = ListSink()
    with pytest.raises(Exception):
        run(make_spec(tmp_path, method="qlora"), sink)
    failed = sink.events[-1]
    assert failed["state"] == "failed" and "NVIDIA GPU" in failed["error"]


def test_bad_data_fails_before_model_download(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"q": 1}\n' * 20, encoding="utf-8")
    sink = ListSink()
    spec = make_spec(tmp_path, base_model="this/model-does-not-exist",
                     dataset={"uri": str(bad)})
    with pytest.raises(Exception):
        run(spec, sink)
    types = [e["type"] for e in sink.events]
    assert types[-2:] == ["report", "status"]
    assert sink.events[-1]["kind"] == "data"  # never reached the (nonexistent) model


def test_spec_rejects_unknown_fields_and_tasks():
    from pydantic import ValidationError

    good = {"job_id": "x", "base_model": "m", "dataset": {"uri": "d"}, "output": {"uri": "o"}}
    JobSpec.model_validate(good)
    with pytest.raises(ValidationError):
        JobSpec.model_validate({**good, "typo_field": 1})
    for task in ("vlm_sft", "image_cls"):  # implemented in M3
        assert JobSpec.model_validate({**good, "task": task}).task == task
    with pytest.raises(ValidationError):
        JobSpec.model_validate({**good, "task": "audio_asr"})
