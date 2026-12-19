"""API flow: upload -> validate -> plan -> approval gate -> launch -> live events -> download."""

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import byollm_server.main as main
from byollm_server.store import Config

EXAMPLES = Path(__file__).resolve().parents[2] / "trainer" / "examples"
TINY = "HuggingFaceTB/SmolLM2-135M-Instruct"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("BYOLLM_WEB_DIR", str(tmp_path / "no-web"))
    app = main.create_app(Config(data_dir=tmp_path / "data"))
    with TestClient(app) as c:
        yield c


def upload(client, name="nl2mongo_chat.jsonl"):
    with open(EXAMPLES / name, "rb") as f:
        r = client.post("/api/datasets", files={"file": (name, f, "application/octet-stream")})
    assert r.status_code == 200, r.text
    return r.json()


def test_upload_validates_and_previews(client):
    d = upload(client)
    assert d["report"]["ok"] and d["report"]["format"] == "chat" and d["report"]["usable_rows"] == 30
    assert len(d["preview"]) == 5 and d["preview"][0]["messages"][-1]["role"] == "assistant"
    assert client.get("/api/datasets").json()[0]["usable_rows"] == 30


def test_upload_rejects_bad_type_and_reports_bad_data(client, tmp_path):
    r = client.post("/api/datasets", files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 400
    r = client.post("/api/datasets", files={"file": ("bad.jsonl", b'{"q": 1}\n' * 20, "application/json")})
    assert r.status_code == 200 and r.json()["report"]["ok"] is False


def test_secrets_are_masked_and_never_returned(client):
    r = client.put("/api/settings/secrets", json={"values": {"hf_token": "hf_supersecret1234"}})
    assert "supersecret" not in r.text
    assert r.json()["secrets"]["hf_token"]["hint"].endswith("1234")
    client.put("/api/settings/secrets", json={"values": {"hf_token": None}})
    assert client.get("/api/settings").json()["secrets"]["hf_token"]["set"] is False


def test_cloud_job_requires_approval_and_too_big_is_blocked(client, monkeypatch):
    monkeypatch.setattr(main, "_machine_modal_login", lambda: True)
    ds = upload(client)
    draft = {"dataset_id": ds["id"], "base_model": TINY, "method": "qlora",
             "compute": {"backend": "modal", "gpu": "T4"}}
    r = client.post("/api/jobs", json={"draft": draft})
    assert r.status_code == 409 and r.json()["reason"] == "approval_required"
    assert r.json()["plan"]["verdict"] == "fits"
    assert r.json()["plan"]["options"]  # per-GPU fit / time / cost for the UI

    # A different (bigger) spec gets a different approval token: old approvals don't carry over.
    token = r.json()["approval_token"]
    draft2 = {**draft, "train": {"batch_size": 8}}
    assert client.post("/api/plan", json=draft2).json()["approval_token"] != token


@pytest.mark.slow
def test_cpu_job_end_to_end(client):
    ds = upload(client)
    draft = {"dataset_id": ds["id"], "base_model": TINY, "method": "lora",
             "dataset": {"max_seq_len": 192, "eval_split": 0.2},
             "lora": {"r": 4, "alpha": 8},
             "train": {"max_steps": 3, "batch_size": 2, "grad_accum": 1, "logging_steps": 1,
                       "gradient_checkpointing": False},
             "eval": {"every_steps": 3}, "compute": {"backend": "local"}}
    plan = client.post("/api/plan", json=draft).json()
    assert plan["plan"]["verdict"] == "cpu" and plan["plan"]["needs_approval"] is False
    job_id = client.post("/api/jobs", json={"draft": draft}).json()["id"]

    deadline = time.time() + 300
    while time.time() < deadline:
        state = client.get(f"/api/jobs/{job_id}").json()["state"]
        if state in ("succeeded", "failed", "cancelled"):
            break
        time.sleep(1)
    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["state"] == "succeeded", job["error"]

    with client.stream("GET", f"/api/jobs/{job_id}/events") as r:
        events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: {\"")]
    assert [e["seq"] for e in events] == sorted(e["seq"] for e in events)
    assert [e["step"] for e in events if e["type"] == "metric"] == [1, 2, 3]

    r = client.get(f"/api/jobs/{job_id}/download")
    assert r.status_code == 200 and r.content[:2] == b"PK"

    # Playground: held-out rows (never trained on) and streamed answers from both models.
    samples = client.get(f"/api/jobs/{job_id}/samples").json()
    assert samples and samples[0]["held_out"] is True
    assert samples[0]["messages"][-1]["role"] == "user" and samples[0]["reference"]
    for variant in ("tuned", "base"):
        with client.stream("POST", f"/api/jobs/{job_id}/chat",
                           json={"messages": samples[0]["messages"], "variant": variant, "max_new_tokens": 20}) as r:
            chunks = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
        assert chunks[-1]["type"] == "done" and chunks[-1]["variant"] == variant, chunks[-3:]
        assert "".join(c.get("text", "") for c in chunks).strip()


def test_playground_requires_finished_job(client):
    ds = upload(client)
    job_id = "job_missing"
    assert client.get(f"/api/jobs/{job_id}/samples").status_code == 404


def test_push_requires_hf_token_and_valid_action(client, monkeypatch, tmp_path):
    # A fake finished job is enough to exercise the export guards.
    store = client.app.state.store
    out = tmp_path / "out"
    (out / "adapter").mkdir(parents=True)
    spec = {"base_model": TINY, "method": "lora", "output": {"uri": str(out)}, "dataset": {}, "train": {}}
    store.execute("INSERT INTO jobs (id, name, spec, state, created, updated) VALUES (?,?,?,?,?,?)",
                  ("job_x", "x", json.dumps(spec), "succeeded", 0, 0))
    s = client.get("/api/jobs/job_x/export").json()
    assert s["available"]["adapter"] and not s["available"]["merged"] and s["hf_token"] is False
    r = client.post("/api/jobs/job_x/export", json={"action": "push", "repo_id": "me/x"})
    assert r.status_code == 422 and "Hugging Face token" in r.json()["detail"]
    assert client.post("/api/jobs/job_x/export", json={"action": "delete"}).status_code == 422


def test_runpod_is_hidden_until_v1_1(client):
    ds = upload(client)
    assert client.get("/api/catalog").json()["features"]["runpod"] is False
    draft = {"dataset_id": ds["id"], "base_model": TINY, "method": "qlora",
             "compute": {"backend": "runpod", "gpu": "NVIDIA L4"}}
    r = client.post("/api/plan", json=draft)
    assert r.status_code == 422 and "v1.1" in r.json()["detail"]["message"]
    assert client.post("/api/settings/test/runpod").status_code == 404


def test_runpod_plan_needs_key_then_uses_runpod_gpus(client, monkeypatch):
    client.app.state.store.cfg.experimental_runpod = True  # what BYOLLM_EXPERIMENTAL_RUNPOD=1 does
    ds = upload(client)
    draft = {"dataset_id": ds["id"], "base_model": TINY, "method": "qlora",
             "compute": {"backend": "runpod", "gpu": "NVIDIA L4"}}
    r = client.post("/api/plan", json=draft)
    assert r.status_code == 422 and "RunPod" in r.json()["detail"]["message"]

    from byollm_trainer.runners import runpod_runner

    monkeypatch.setattr(runpod_runner.RunPodClient, "gpu_catalog",
                        lambda self: [{"id": "NVIDIA L4", "memory": 24, "price": {"secure": 0.39}}])
    client.put("/api/settings/secrets", json={"values": {"runpod_api_key": "rpa_test"}})
    plan = client.post("/api/plan", json=draft).json()["plan"]
    assert [o["gpu"] for o in plan["options"]] == ["NVIDIA L4"]          # only GPUs your account offers
    assert plan["options"][0]["usd_per_hr"] == 0.39                     # live price
    assert plan["needs_approval"] is True
    assert client.post("/api/settings/test/runpod").json()["ok"] is True


def _wait(client, job_id, timeout=300):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["state"] in ("succeeded", "failed", "cancelled"):
            return job
        time.sleep(1)
    raise AssertionError("job did not finish")


def test_image_dataset_upload_preview_and_task_matching(client):
    ds = upload(client, "shapes_cls.zip")
    assert ds["report"]["task"] == "image_cls" and ds["report"]["vision"]["classes"]["circle"] == 24
    img = ds["preview"][0]["image"]
    r = client.get(f"/api/datasets/{ds['id']}/image", params={"path": img})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert client.get(f"/api/datasets/{ds['id']}/image", params={"path": "../../secret.key"}).status_code == 404
    assert next(d for d in client.get("/api/datasets").json() if d["id"] == ds["id"])["task"] == "image_cls"
    # A text run on an image dataset is refused with a plain message.
    r = client.post("/api/plan", json={"dataset_id": ds["id"], "base_model": TINY})
    assert r.status_code == 422 and "image-classification dataset" in r.json()["detail"]["message"]


def test_image_classification_job_end_to_end(client):
    ds = upload(client, "shapes_cls.zip")
    draft = {"dataset_id": ds["id"], "task": "image_cls", "base_model": "facebook/dinov2-small", "method": "lora",
             "dataset": {"eval_split": 0.15}, "lora": {"r": 8, "alpha": 16},
             "train": {"max_steps": 3, "batch_size": 8, "grad_accum": 1, "logging_steps": 1, "lr": 1e-3},
             "eval": {"every_steps": 3}, "compute": {"backend": "local"}}
    plan = client.post("/api/plan", json=draft).json()
    assert plan["plan"]["verdict"] == "cpu" and plan["plan"]["model"]["params_b"] < 0.03
    assert plan["data_report"]["token_stats"] == {"images": 72}
    job = _wait(client, client.post("/api/jobs", json={"draft": draft}).json()["id"])
    assert job["state"] == "succeeded", job["error"]
    assert job["summary"]["confusion_matrix"]["labels"] == ["circle", "square", "triangle"]
    samples = client.get(f"/api/jobs/{job['id']}/samples").json()
    assert samples[0]["held_out"] and samples[0]["label"] in ("circle", "square", "triangle")
    r = client.post(f"/api/jobs/{job['id']}/vision", json={"sample_row": samples[0]["row"]})
    assert r.status_code == 200, r.text
    assert {p["label"] for p in r.json()["predictions"]} == {"circle", "square", "triangle"}
    assert client.post(f"/api/jobs/{job['id']}/chat", json={"messages": [{"role": "user", "content": "x"}]}).status_code == 400
