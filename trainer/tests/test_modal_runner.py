"""Modal runner logic that can be checked without a Modal account (no network)."""

import queue

import pytest

pytest.importorskip("modal")

from byollm_trainer.events import ListSink  # noqa: E402
from byollm_trainer.runners import modal_runner as mr  # noqa: E402
from byollm_trainer.spec import JobSpec  # noqa: E402


class FakeQueue:
    def __init__(self, batches):
        self.batches = list(batches)

    def get_many(self, n, block=True, timeout=None):
        batch = self.batches.pop(0) if self.batches else []
        if not batch:
            raise queue.Empty  # what modal.Queue does on timeout
        return batch


class FakeCall:
    def __init__(self, polls_until_done, result=None, error=None):
        self.left, self.result, self.error = polls_until_done, result, error

    def get(self, timeout=None):
        if self.left > 0:
            self.left -= 1
            raise TimeoutError
        if self.error:
            raise self.error
        return self.result


def test_cloud_packages_are_pinned_without_local_tags():
    pin = mr._pin("torch")
    assert pin.startswith("torch==") and "+" not in pin


def test_pump_forwards_events_in_order_and_drains_tail():
    q = FakeQueue([[{"n": 1}], [], [{"n": 2}, {"n": 3}], [{"n": 4}]])
    sink = ListSink()
    result = mr._pump(FakeCall(polls_until_done=2, result={"ok": True}), q, sink, poll_s=0)
    assert result == {"ok": True}
    assert [e["n"] for e in sink.events] == [1, 2, 3, 4]


def test_pump_reraises_remote_failure_after_draining():
    q = FakeQueue([[{"type": "status", "state": "training"}], [{"type": "status", "state": "failed"}]])
    sink = ListSink()
    with pytest.raises(RuntimeError, match="boom"):
        mr._pump(FakeCall(polls_until_done=0, error=RuntimeError("boom")), q, sink, poll_s=0)
    assert sink.events[-1]["state"] == "failed"


def test_bad_data_fails_locally_before_touching_modal(tmp_path, monkeypatch):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"x": 1}\n' * 20, encoding="utf-8")

    def explode(*a, **k):
        raise AssertionError("Modal must not be contacted for invalid data")

    monkeypatch.setattr(mr.volume, "batch_upload", explode)
    monkeypatch.setattr(mr.app, "run", explode)
    spec = JobSpec.model_validate({
        "job_id": "j", "base_model": "m", "method": "qlora",
        "dataset": {"uri": str(bad)}, "output": {"uri": str(tmp_path / "o")},
        "compute": {"backend": "modal", "gpu": "T4"},
    })
    sink = ListSink()
    with pytest.raises(Exception, match="Could not recognise"):
        mr.run_on_modal(spec, sink)
    assert sink.events[-1]["state"] == "failed" and sink.events[-1]["kind"] == "data"


def test_gpu_is_required(tmp_path):
    spec = JobSpec.model_validate({
        "job_id": "j", "base_model": "m", "dataset": {"uri": "d.jsonl"},
        "output": {"uri": "o"}, "compute": {"backend": "modal"},
    })
    with pytest.raises(ValueError, match="compute.gpu"):
        mr.run_on_modal(spec, ListSink())


def test_remote_paths_layout():
    spec = JobSpec.model_validate({
        "job_id": "job1", "base_model": "m", "dataset": {"uri": "examples/data.jsonl"}, "output": {"uri": "o"},
    })
    local, ds, run = mr._remote_paths(spec)
    assert local == "examples/data.jsonl"
    assert str(ds) == "/datasets/job1/data.jsonl" and str(run) == "/runs/job1"


def test_image_zip_is_validated_with_the_image_loader_before_modal(tmp_path, monkeypatch):
    import zipfile

    bad = tmp_path / "one_class.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("cats/readme.txt", "no images here")
    monkeypatch.setattr(mr.volume, "batch_upload", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no upload")))
    spec = JobSpec.model_validate({
        "job_id": "j", "task": "image_cls", "base_model": "facebook/dinov2-small", "method": "lora",
        "dataset": {"uri": str(bad)}, "output": {"uri": str(tmp_path / "o")},
        "compute": {"backend": "modal", "gpu": "T4"},
    })
    sink = ListSink()
    with pytest.raises(Exception, match="needs at least 2"):
        mr.run_on_modal(spec, sink)
    assert sink.events[-1]["kind"] == "data"


def test_cloud_image_has_pillow():
    assert mr._pin("pillow").startswith("pillow==")
