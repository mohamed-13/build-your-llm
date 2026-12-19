"""Record the GitHub Pages demo from a running install (http://localhost:3000).

Captures what each screen shows: datasets, runs and their event streams, playground answers for
every held-out example, and pre-flight plans for every curated model x method x GPU (plus the
plans after applying each suggestion). Local paths and credential hints are stripped.

  cd server && uv run python ../web/scripts/record_demo.py      # then: cd web && npm run build:demo
"""

from __future__ import annotations

import copy
import json
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "http://localhost:3000"
REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "web" / "public" / "demo"
DATA = REPO / "data"

# Mirrors web/src/pages/NewRun.tsx (DEFAULT + TASK_DEFAULTS): the drafts the UI sends before any edits.
BASE_DRAFT = {"dataset": {"max_seq_len": 512, "eval_split": 0.1}, "lora": {"r": 16, "alpha": 32},
              "train": {"epochs": 3, "lr": 2e-4, "batch_size": 4, "grad_accum": 4, "gradient_checkpointing": True},
              "eval": {"every_steps": 50}}
TASK_DEFAULTS = {
    "text_sft": {"dataset": {"max_seq_len": 512},
                 "train": {"epochs": 3, "lr": 2e-4, "batch_size": 4, "grad_accum": 4, "gradient_checkpointing": True}},
    "image_cls": {"dataset": {"max_seq_len": 512},
                  "train": {"epochs": 5, "lr": 5e-4, "batch_size": 16, "grad_accum": 1, "gradient_checkpointing": False}},
    "vlm_sft": {"dataset": {"max_seq_len": 1024, "image_size": 512},
                "train": {"epochs": 3, "lr": 1e-4, "batch_size": 2, "grad_accum": 4, "gradient_checkpointing": True}},
}
METHODS = {"text_sft": ["lora", "qlora", "full"], "image_cls": ["lora", "full"], "vlm_sft": ["lora", "qlora", "full"]}


def call(method: str, path: str, body=None, timeout=900):
    req = urllib.request.Request(API + path, method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def get(path):
    st, raw = call("GET", path)
    assert st == 200, (path, st, raw[:200])
    return json.loads(raw)


def sse(method, path, body=None):
    st, raw = call(method, path, body)
    out = []
    for line in raw.decode("utf-8").splitlines():
        if line.startswith("data: {"):
            ev = json.loads(line[6:])
            if ev.get("type"):  # skip the stream's empty end marker
                out.append(ev)
    return out


def merge(base, patch):
    out = copy.deepcopy(base)
    for k, v in patch.items():
        out[k] = {**out.get(k, {}), **v} if isinstance(v, dict) else v
    return out


def plan_key(d, loose=False):  # must match planKey() in web/src/demo.ts
    c, t, ds = d.get("compute", {}), d.get("train", {}), d.get("dataset", {})
    parts = [d.get("task", "text_sft"), d["base_model"], d["method"], c.get("backend"),
             "" if c.get("backend") == "local" else (c.get("gpu") or "")]
    if not loose:
        parts += [str(t.get("batch_size")), str(t.get("grad_accum")), "true" if t.get("gradient_checkpointing") else "false",
                  str(ds.get("max_seq_len"))]
    return "|".join(parts)


def main() -> int:
    t0 = time.time()
    plans_only = "--plans-only" in sys.argv  # keep recorded runs/answers, re-record pre-flight plans
    if plans_only:
        fx = json.loads((OUT / "fixtures.json").read_text(encoding="utf-8"))
        fx["plans"] = []
        record_plans(fx, fx["routes"]["GET /api/catalog"], {
            d.get("task", "text_sft"): d["id"] for d in fx["routes"]["GET /api/datasets"]}, t0)
        return write(fx, t0)
    fx = {"routes": {}, "events": {}, "chat": {}, "vision": {}, "plans": [], "recorded": time.strftime("%Y-%m-%d")}
    R = fx["routes"]

    health = get("/api/health")
    R["GET /api/health"] = {**health, "local_gpu_gb": None, "features": {"runpod": False}}
    cat = get("/api/catalog")
    cat["runpod_gpus"], cat["features"] = [], {"runpod": False}
    R["GET /api/catalog"] = cat
    s = get("/api/settings")  # never ship whether keys are saved, or any hint of them
    s["secrets"] = {k: {**v, "set": False, "hint": None} for k, v in s["secrets"].items()}
    s["modal_machine_login"] = False
    R["GET /api/settings"] = s

    datasets = get("/api/datasets")
    keep = {"nl2mongo_chat.jsonl", "shapes_cls.zip", "shapes_vlm.zip"}
    datasets = [d for d in datasets if d["name"] in keep]
    R["GET /api/datasets"] = datasets
    by_task = {}
    for d in datasets:
        R[f"GET /api/datasets/{d['id']}"] = get(f"/api/datasets/{d['id']}")
        by_task.setdefault(d.get("task", "text_sft"), d["id"])

    jobs = [j for j in get("/api/jobs") if j["state"] == "succeeded" and j["dataset_id"] in {d["id"] for d in datasets}]
    R["GET /api/jobs"] = jobs
    for j in jobs:
        jid = j["id"]
        detail = get(f"/api/jobs/{jid}")
        R[f"GET /api/jobs/{jid}"] = detail
        fx["events"][jid] = sse("GET", f"/api/jobs/{jid}/events")
        exp = get(f"/api/jobs/{jid}/export")
        R[f"GET /api/jobs/{jid}/export"] = {**exp, "task": None, "hf_token": False}
        samples = get(f"/api/jobs/{jid}/samples")
        R[f"GET /api/jobs/{jid}/samples"] = samples
        task = detail["spec"].get("task", "text_sft")
        print(f"[job] {jid} {task}: {len(samples)} samples", file=sys.stderr)
        for smp in samples:
            row = str(smp["row"])
            if task == "text_sft":
                for v in ("tuned", "base"):
                    evs = sse("POST", f"/api/jobs/{jid}/chat",
                              {"messages": smp["messages"], "variant": v, "max_new_tokens": 200, "temperature": 0})
                    text = "".join(e.get("text", "") for e in evs if e["type"] == "token")
                    done = next((e for e in evs if e["type"] == "done"), {"type": "done", "variant": v})
                    fx["chat"].setdefault(jid, {}).setdefault(row, {})[v] = {"text": text, "done": done}
            else:
                for v in (("tuned",) if task == "image_cls" else ("tuned", "base")):
                    st, raw = call("POST", f"/api/jobs/{jid}/vision", {"sample_row": smp["row"], "variant": v})
                    if st == 200:
                        fx["vision"].setdefault(jid, {}).setdefault(row, {})[v] = json.loads(raw)
        copy_images(R, samples, j["dataset_id"])

    record_plans(fx, cat, by_task, t0)
    return write(fx, t0)


def record_plans(fx, cat, by_task, t0):
    gpus = [g["id"] for g in cat["gpus"]]
    seen = set()

    def record(draft):
        k = plan_key(draft)
        if k in seen:
            return None
        seen.add(k)
        st, raw = call("POST", "/api/plan", draft)
        body = json.loads(raw)
        if st == 200:
            body.pop("spec", None)
        fx["plans"].append({"key": k, "loose": plan_key(draft, loose=True), "status": st, "response": body})
        return body if st == 200 else None

    for task, ds_id in by_task.items():
        models = [m["id"] for m in cat["models"] if m["task"] == task]
        defaults = merge(BASE_DRAFT, TASK_DEFAULTS[task])
        for model in models:
            for method in METHODS[task]:
                for compute in [{"backend": "local", "gpu": None}] + [{"backend": "modal", "gpu": g} for g in gpus]:
                    draft = merge(defaults, {"dataset_id": ds_id, "task": task, "base_model": model, "method": method,
                                             "compute": compute})
                    res = record(draft)
                    for sug in (res or {}).get("plan", {}).get("suggestions", []):
                        if sug["kind"] != "model":
                            record(merge(draft, sug["changes"]))
            print(f"[plans] {task} {model}: {len(fx['plans'])} total, {time.time() - t0:.0f}s", file=sys.stderr)



def write(fx, t0) -> int:
    for f in (REPO / "bench" / "results").glob("*.json"):
        shutil.copy(f, REPO / "web" / "public" / "benchmark.json")  # the (single) published result
    OUT.mkdir(parents=True, exist_ok=True)
    from byollm_trainer.events import finite

    text = json.dumps(finite(fx), separators=(",", ":"), allow_nan=False)  # browsers reject NaN
    text = scrub(text)
    (OUT / "fixtures.json").write_text(text, encoding="utf-8")
    print(f"[done] {len(text) / 1e6:.2f} MB, {len(fx['plans'])} plans, {time.time() - t0:.0f}s", file=sys.stderr)
    return 0


def copy_images(R, samples, ds_id):
    detail = R.get(f"GET /api/datasets/{ds_id}") or {}
    paths = {p["image"] for p in detail.get("preview", []) if isinstance(p, dict) and p.get("image")}
    paths |= {s["image"] for s in samples if s.get("image")}
    if not paths:
        return
    ds_dir = DATA / "datasets" / ds_id
    roots = [p for p in ds_dir.glob("*.extracted")]
    if not roots:
        return
    root = roots[0]
    inner = [p for p in root.iterdir() if p.is_dir()]
    if len(inner) == 1 and not any(p.is_file() for p in root.iterdir()):
        root = inner[0]
    for rel in paths:
        src = root / rel
        dst = OUT / "images" / ds_id / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)


def scrub(text: str) -> str:
    """Remove this machine's paths (user name, folders) from everything that gets published."""
    roots = {str(REPO), str(REPO).replace("\\", "/"), str(Path.home()), str(Path.home()).replace("\\", "/")}
    for root in sorted(roots, key=len, reverse=True):  # the repo first: it lives inside the home folder
        for variant in (root, json.dumps(root)[1:-1]):
            text = text.replace(variant, "~")
    text = re.sub(r"[A-Za-z]:(\\\\|/)Users(\\\\|/)[^\\/\"]+", "~", text)
    # anything already scrubbed down to the home folder: drop the folders up to the repo too
    text = re.sub(r"~(?:(?:\\\\|/)[^\\/\"]+)*?(?:\\\\|/)build-your-llm", "~", text)
    return text


if __name__ == "__main__":
    raise SystemExit(main())
