"""Playground generation with a tiny model: base vs adapter from one load. Marked slow."""

import pytest

from byollm_trainer.events import ListSink
from byollm_trainer.spec import JobSpec
from byollm_trainer.train import run

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


@pytest.fixture(scope="module")
def adapter_dir(tmp_path_factory):
    from pathlib import Path

    out = tmp_path_factory.mktemp("run")
    spec = JobSpec.model_validate({
        "job_id": "g", "base_model": MODEL, "method": "lora",
        "dataset": {"uri": str(Path(__file__).parent.parent / "examples" / "nl2mongo_chat.jsonl"), "eval_split": 0,
                    "max_seq_len": 192},
        "lora": {"r": 8, "alpha": 16},
        "train": {"max_steps": 30, "lr": 1e-3, "batch_size": 4, "grad_accum": 1, "gradient_checkpointing": False},
        "output": {"uri": str(out)},
    })
    run(spec, ListSink())
    return out / "adapter"


@pytest.mark.slow
def test_base_and_tuned_from_one_load(adapter_dir):
    from byollm_trainer.infer import Generator

    g = Generator(MODEL, adapter_dir)
    msgs = [{"role": "system", "content": "You translate questions about the shop database into MongoDB queries. "
                                          "Reply with the query only."},
            {"role": "user", "content": "Customers from Texas"}]
    events = list(g.stream(msgs, "tuned", max_new_tokens=40))
    tuned = "".join(e["text"] for e in events if e["type"] == "token")
    assert events[-1]["type"] == "done" and events[-1]["tokens"] > 0
    base = g.generate(msgs, "base", max_new_tokens=40)
    assert tuned.strip() and base.strip()
    assert "db." in tuned          # learned the task's output style after 30 steps
    assert tuned != base           # the adapter really changes behaviour


@pytest.mark.slow
def test_base_only_generator_rejects_tuned():
    from byollm_trainer.infer import Generator

    g = Generator(MODEL)
    assert g.generate([{"role": "user", "content": "Hi"}], "base", max_new_tokens=5).strip()
    with pytest.raises(ValueError, match="No adapter"):
        list(g.stream([{"role": "user", "content": "Hi"}], "tuned"))
