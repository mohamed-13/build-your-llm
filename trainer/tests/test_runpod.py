"""RunPod backend. A fake RunPod API launches the REAL pod bootstrap on this machine from the exact
create-pod request (env, entrypoint payload), so the whole protocol runs: auth, uploads, training,
events, chunked downloads, and termination. Only the cloud itself is simulated."""

import base64
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pytest

from byollm_trainer.events import ListSink
from byollm_trainer.runners import runpod_runner as rr
from byollm_trainer.spec import JobSpec

EXAMPLES = Path(__file__).parent.parent / "examples"
MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeRunPod:
    """Stands in for api.runpod.io: create_pod boots the bootstrap locally with the request's env."""

    def __init__(self, tmp: Path):
        self.tmp, self.port, self.proc, self.terminated, self.body = tmp, free_port(), None, [], None

    def create_pod(self, body):
        self.body = body
        env = {k: v for k, v in body["env"].items()}
        boot = self.tmp / "boot.py"
        boot.write_bytes(base64.b64decode(env.pop("BYOLLM_BOOTSTRAP")))
        work = self.tmp / "pod-work"
        self.proc = subprocess.Popen(
            [sys.executable, str(boot)],
            env={**__import__("os").environ, **env, "BYOLLM_WORK": str(work), "BYOLLM_PORT": str(self.port),
                 "BYOLLM_PYTHON": sys.executable},
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        return {"id": "pod_test", "cost": 0.43, "status": "PROVISIONING"}

    def get_pod(self, pod_id):
        return {"id": pod_id, "status": "RUNNING"}

    def terminate(self, pod_id):
        self.terminated.append(pod_id)
        if self.proc:
            self.proc.terminate()
            self.proc.wait(10)

    def url(self, pod_id):
        return f"http://127.0.0.1:{self.port}"


def make_spec(tmp_path, **over):
    base = {
        "job_id": "rp", "base_model": MODEL, "method": "lora",
        "dataset": {"uri": str(EXAMPLES / "nl2mongo_chat.jsonl"), "eval_split": 0.2, "max_seq_len": 192},
        "lora": {"r": 4, "alpha": 8},
        "train": {"max_steps": 2, "batch_size": 2, "grad_accum": 1, "logging_steps": 1,
                  "gradient_checkpointing": False},
        "eval": {"every_steps": 2},
        "output": {"uri": str(tmp_path / "local-out")},
        "compute": {"backend": "runpod", "gpu": "NVIDIA L4", "timeout_min": 30},
    }
    base.update(over)
    return JobSpec.model_validate(base)


@pytest.fixture()
def fake(tmp_path, monkeypatch):
    monkeypatch.setattr(rr, "pod_dependencies", lambda: [])  # this machine already has them
    f = FakeRunPod(tmp_path)
    yield f
    if f.proc and f.proc.poll() is None:
        f.proc.kill()


# ---------------------------------------------------------------- request shape (matches API v2 schema)

def test_pod_request_shape(tmp_path):
    body = rr.pod_request(make_spec(tmp_path), "tok", "byollm-rp")
    assert body["image"] == "python:3.11-slim" and body["gpu"] == {"id": "NVIDIA L4", "count": 1}
    assert body["cloud"] == "SECURE" and body["ports"] == ["8000/http"]
    assert datetime.fromisoformat(body["stopAt"]) > datetime.now(timezone.utc)  # server-side auto-stop
    assert "RUNPOD_API_KEY" not in body["env"]  # the user's key never goes into the pod
    assert base64.b64decode(body["env"]["BYOLLM_BOOTSTRAP"]).startswith(b'"""Runs INSIDE')


def test_trainer_zip_contains_package():
    import io
    import zipfile

    names = zipfile.ZipFile(io.BytesIO(rr.trainer_zip())).namelist()
    assert "byollm_trainer/train.py" in names and "byollm_trainer/runners/runpod_bootstrap.py" in names


# ---------------------------------------------------------------- full protocol

@pytest.mark.slow
def test_end_to_end_through_pod_protocol(tmp_path, fake):
    sink = ListSink()
    summary = rr.run_on_runpod(make_spec(tmp_path), sink, client=fake, url_for=fake.url, poll_s=0.3)

    assert summary["steps"] == 2
    assert fake.terminated == ["pod_test"]
    assert (tmp_path / "local-out" / "adapter" / "adapter_model.safetensors").exists()
    assert not (tmp_path / "local-out" / "checkpoints").exists()
    types = [(e["type"], e.get("state")) for e in sink.events]
    assert ("remote", None) in types
    # 'succeeded' only after the results are downloaded, and the pod is terminated last.
    logs = [e.get("msg", "") for e in sink.events if e["type"] == "log"]
    i_down = next(i for i, e in enumerate(sink.events) if "downloaded" in e.get("msg", ""))
    i_ok = next(i for i, e in enumerate(sink.events) if e.get("state") == "succeeded")
    assert i_down < i_ok
    assert "terminated" in logs[-1]


@pytest.mark.slow
def test_failed_training_still_terminates_pod(tmp_path, fake):
    sink = ListSink()
    with pytest.raises(rr.RunPodError):
        rr.run_on_runpod(make_spec(tmp_path, base_model="this-org/does-not-exist-model"), sink,
                         client=fake, url_for=fake.url, poll_s=0.3)
    assert fake.terminated == ["pod_test"]
    assert any(e.get("state") == "failed" for e in sink.events)


def test_bad_data_never_creates_a_pod(tmp_path, fake):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"x": 1}\n' * 20, encoding="utf-8")
    with pytest.raises(Exception, match="Could not recognise"):
        rr.run_on_runpod(make_spec(tmp_path, dataset={"uri": str(bad)}), ListSink(), client=fake, url_for=fake.url)
    assert fake.body is None and fake.terminated == []


# ---------------------------------------------------------------- bootstrap security

def test_bootstrap_rejects_bad_token_and_path_traversal(tmp_path, fake):
    body = rr.pod_request(make_spec(tmp_path), "right-token", "x")
    fake.create_pod(body)
    s = rr.PodSession(fake.url("x"), "right-token")
    for _ in range(50):
        if s.ready():
            break
        time.sleep(0.1)
    bad = rr.PodSession(fake.url("x"), "wrong-token")
    with pytest.raises(urllib.error.HTTPError) as e:
        bad.json("GET", "/health")
    assert e.value.code == 401
    with pytest.raises(urllib.error.HTTPError) as e:
        s.json("GET", "/file?path=../in/spec.json")
    assert e.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as e:
        s.upload("..evil", b"x")
    assert e.value.code == 400
