"""FastAPI app: REST + Server-Sent Events. Serves the built web UI at / when present."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from byollm_trainer.data import DataError, prepare
from byollm_trainer.estimate import GPUS, RUNPOD_GPUS, plan_job, plan_to_dict
from byollm_trainer.spec import JobSpec
from byollm_trainer.vision_data import open_dataset_root, prepare_images
from byollm_trainer.vision_data import preview as image_preview

from . import catalog
from .jobs import TERMINAL, JobManager
from .exporter import Exporter
from .playground import Playground, held_out_samples
from .store import SECRET_NAMES, Config, Store

MAX_UPLOAD = 2 * 1024**3
ALLOWED_EXT = {".jsonl", ".json", ".csv", ".parquet", ".zip"}
IMAGE_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
MAX_PLAYGROUND_IMAGE = 10 * 1024 * 1024
VLM_STATS_SAMPLE = 40  # rows encoded to estimate tokens for the plan (images make this slow-ish)


# --------------------------------------------------------------------------- models


class Draft(BaseModel):
    """What the wizard sends: a JobSpec without server-owned fields (ids, paths)."""

    name: str | None = None
    dataset_id: str
    base_model: str
    method: str = "lora"
    task: str = "text_sft"
    trust_remote_code: bool = False
    dataset: dict[str, Any] = Field(default_factory=dict)   # format, eval_split, max_seq_len, ...
    lora: dict[str, Any] = Field(default_factory=dict)
    train: dict[str, Any] = Field(default_factory=dict)
    eval: dict[str, Any] = Field(default_factory=dict)
    compute: dict[str, Any] = Field(default_factory=dict)


class LaunchRequest(BaseModel):
    draft: Draft
    approval_token: str | None = None
    force: bool = False  # launch even if the plan says it will not fit


class VisionChatRequest(BaseModel):
    """Ask the fine-tuned (or base) model about an image from the dataset (or an uploaded one)."""

    sample_row: int | None = None
    image_b64: str | None = None
    prompt: str | None = None
    variant: str = Field(default="tuned", pattern="^(base|tuned)$")
    max_new_tokens: int = Field(default=96, ge=1, le=256)


class ChatRequest(BaseModel):
    messages: list[dict[str, str]]
    variant: str = Field(default="tuned", pattern="^(base|tuned)$")
    max_new_tokens: int = Field(default=200, ge=1, le=512)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class ExportRequest(BaseModel):
    action: str = Field(pattern="^(merge|push)$")
    kind: str | None = Field(default=None, pattern="^(adapter|merged|model)$")
    repo_id: str | None = None
    private: bool = True


class SecretsUpdate(BaseModel):
    values: dict[str, str | None]


# --------------------------------------------------------------------------- app


def create_app(cfg: Config | None = None) -> FastAPI:
    cfg = cfg or Config.from_env()
    store = Store(cfg)
    jobs = JobManager(store)
    token_cache: dict[tuple, dict[str, Any]] = {}
    runpod_live: dict[str, Any] = {"at": 0.0, "catalog": None}

    def runpod_catalog() -> dict[str, dict[str, Any]]:
        """Static RunPod GPU table, with live prices/VRAM when a key is saved (cached 1 hour)."""
        key = store.get_secret("runpod_api_key")
        if key and time.time() - runpod_live["at"] > 3600:
            runpod_live["at"] = time.time()
            try:
                from byollm_trainer.runners.runpod_runner import RunPodClient

                live = {g["id"]: g for g in RunPodClient(key).gpu_catalog()}
                cat = {}
                for gid, info in RUNPOD_GPUS.items():
                    if gid in live:
                        price = (live[gid].get("price") or {}).get("secure")
                        cat[gid] = {**info, "vram_gb": live[gid].get("memory") or info["vram_gb"],
                                    **({"usd_per_hr": float(price)} if isinstance(price, (int, float)) else {}),
                                    "live": True}
                runpod_live["catalog"] = cat or None
            except Exception:  # noqa: BLE001 - fall back to the static table
                runpod_live["catalog"] = None
        return runpod_live["catalog"] or RUNPOD_GPUS
    playground = Playground(lambda: store.get_secret("hf_token"))
    exporter = Exporter(lambda: store.get_secret("hf_token"))

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        jobs.attach_loop(asyncio.get_running_loop())
        jobs.recover_after_restart()
        yield

    app = FastAPI(title="Build Your LLM", version="0.1.0", lifespan=lifespan)
    app.state.store, app.state.jobs = store, jobs

    # ------------------------------------------------------------------ helpers

    def get_dataset(dataset_id: str) -> dict[str, Any]:
        rows = store.query("SELECT * FROM datasets WHERE id = ?", (dataset_id,))
        if not rows:
            raise HTTPException(404, f"Dataset {dataset_id} not found")
        d = rows[0]
        d["report"] = json.loads(d["report"]) if d["report"] else None
        return d

    def build_spec(draft: Draft, job_id: str) -> JobSpec:
        ds = get_dataset(draft.dataset_id)
        try:
            return JobSpec.model_validate({
                "job_id": job_id, "task": draft.task, "base_model": draft.base_model, "method": draft.method,
                "trust_remote_code": draft.trust_remote_code,
                "dataset": {**draft.dataset, "uri": ds["path"]},
                "lora": draft.lora, "train": draft.train, "eval": draft.eval, "compute": draft.compute,
                "output": {"uri": str(cfg.data_dir / "runs" / job_id / "output")},
            })
        except ValidationError as e:
            raise HTTPException(422, json.loads(e.json(include_url=False))) from e

    def token_stats(spec: JobSpec, dataset_id: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        d = spec.dataset
        ds_task = (get_dataset(dataset_id)["report"] or {}).get("task", "text_sft")
        if ds_task != spec.task:
            names = {"text_sft": "a text", "image_cls": "an image-classification", "vlm_sft": "a vision-language"}
            raise HTTPException(422, {"message": f"This is {names.get(ds_task, ds_task)} dataset, but the run is "
                                                 f"set up for {names.get(spec.task, spec.task)} task. Pick a "
                                                 "matching dataset."})
        if spec.task != "text_sft":
            return vision_stats(spec, dataset_id)
        key = (dataset_id, spec.base_model, d.max_seq_len, d.format, json.dumps(d.column_map), d.system_prompt)
        if key not in token_cache:
            from transformers import AutoTokenizer

            from byollm_trainer.tokenization import encode_all, summarize_token_stats

            try:
                train, evals, report = prepare(d.uri, d.format, d.column_map, d.system_prompt, d.eval_split)
            except DataError as e:
                raise HTTPException(422, {"message": str(e), "report": e.report.to_dict() if e.report else None})
            try:
                tok = AutoTokenizer.from_pretrained(spec.base_model, token=store.get_secret("hf_token"),
                                                    trust_remote_code=spec.trust_remote_code)
            except Exception as e:  # noqa: BLE001
                raise HTTPException(422, {"message": _model_error(spec.base_model, e)}) from e
            encode_all(train + evals, tok, d.max_seq_len, report)
            summarize_token_stats(report)
            token_cache[key] = report.to_dict()
        report = token_cache[key]
        return report.get("token_stats"), report

    def vision_stats(spec: JobSpec, dataset_id: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        d = spec.dataset
        key = (dataset_id, spec.task, spec.base_model, d.max_seq_len, d.image_size, d.system_prompt)
        if key not in token_cache:
            try:
                train, evals, report = prepare_images(d.uri, spec.task, d.eval_split, spec.train.seed, d.system_prompt)
            except DataError as e:
                raise HTTPException(422, {"message": str(e), "report": e.report.to_dict() if e.report else None})
            if spec.task == "image_cls":
                report.token_stats = {"images": len(train) + len(evals)}
            else:  # encode a sample with the real processor: image tokens depend on the model
                from transformers import AutoProcessor

                from byollm_trainer.vision_train import configure_vlm_processor, encode_vlm

                try:
                    proc = AutoProcessor.from_pretrained(spec.base_model, token=store.get_secret("hf_token"),
                                                         trust_remote_code=spec.trust_remote_code)
                except Exception as e:  # noqa: BLE001
                    raise HTTPException(422, {"message": _model_error(spec.base_model, e)}) from e
                configure_vlm_processor(proc, d.image_size)
                rows = train + evals
                sample = rows[:VLM_STATS_SAMPLE]
                lens, too_long = [], 0
                for ex in sample:
                    r = encode_vlm(proc, ex, d.max_seq_len)
                    if isinstance(r, str):
                        too_long += r.startswith("too long")
                    else:
                        lens.append(len(r["input_ids"]))
                lens.sort()
                if lens:
                    scale = len(rows) / len(sample)
                    report.token_stats = {
                        "min": lens[0], "median": lens[len(lens) // 2], "p95": lens[int(0.95 * (len(lens) - 1))],
                        "max": lens[-1], "total_tokens": int(sum(lens) * scale), "max_seq_len": d.max_seq_len,
                        "truncated": 0, "sampled_rows": len(sample), "note": "includes image tokens"}
                if too_long:
                    report.warnings.append(f"{too_long} of {len(sample)} sampled rows are longer than max_seq_len "
                                           f"({d.max_seq_len}) and will be skipped. Raise max_seq_len or lower the "
                                           "image size.")
            token_cache[key] = report.to_dict()
        report = token_cache[key]
        return report.get("token_stats"), report

    def make_plan(draft: Draft) -> dict[str, Any]:
        spec = build_spec(draft, "plan")
        stats, report = token_stats(spec, draft.dataset_id)
        if spec.compute.backend == "modal":
            ready = bool(store.compute_env().get("MODAL_TOKEN_ID")) or _machine_modal_login()
            if not ready:
                raise HTTPException(422, {"message": "Modal is not connected. Add your Modal token in Settings."})
        catalog = None
        if spec.compute.backend == "runpod" and not cfg.experimental_runpod:
            raise HTTPException(422, {"message": "RunPod support is coming in the next version (v1.1). "
                                                 "Use this machine or Modal for now."})
        if spec.compute.backend == "runpod":
            if not store.get_secret("runpod_api_key"):
                raise HTTPException(422, {"message": "RunPod is not connected. Add your RunPod API key in Settings."})
            catalog = runpod_catalog()
        try:
            plan = plan_to_dict(plan_job(spec, stats, local_vram_gb=_local_vram(), catalog=catalog))
        except Exception as e:  # noqa: BLE001
            raise HTTPException(422, {"message": _model_error(spec.base_model, e)}) from e
        canonical = spec.model_dump(exclude={"job_id", "output"})
        token = hashlib.sha256(json.dumps([canonical, plan["verdict"]], sort_keys=True).encode()).hexdigest()[:16]
        return {"plan": plan, "approval_token": token, "data_report": report, "spec": canonical}

    # ------------------------------------------------------------------ meta

    @app.get("/api/health")
    def health():
        return {"ok": True, "version": "0.1.0", "local_gpu_gb": _local_vram(),
                "features": {"runpod": cfg.experimental_runpod}}

    @app.get("/api/catalog")
    def get_catalog():
        return {"models": catalog.MODELS, "presets": catalog.PRESETS,
                "gpus": [{"id": k, **v} for k, v in GPUS.items()],
                "runpod_gpus": [{"id": k, **v} for k, v in runpod_catalog().items()]
                if cfg.experimental_runpod else [],
                "features": {"runpod": cfg.experimental_runpod}}

    # ------------------------------------------------------------------ settings

    @app.get("/api/settings")
    def get_settings():
        return {"secrets": store.masked_secrets(), "modal_machine_login": _machine_modal_login()}

    @app.put("/api/settings/secrets")
    def put_secrets(body: SecretsUpdate):
        for name, value in body.values.items():
            if name not in SECRET_NAMES:
                raise HTTPException(400, f"Unknown secret {name}")
            store.set_secret(name, value)
        return get_settings()

    @app.post("/api/settings/test/{provider}")
    def test_provider(provider: str):
        env = {**os.environ, **store.compute_env()}
        if provider == "modal":
            r = subprocess.run([sys.executable, "-m", "modal", "profile", "current"], env=env,
                               capture_output=True, text=True, timeout=60)
            source = "saved token" if store.get_secret("modal_token_id") else "this machine's Modal login"
            if r.returncode == 0 and r.stdout.strip():
                return {"ok": True, "detail": f"Connected to workspace '{r.stdout.strip()}' ({source})."}
            return {"ok": False, "detail": "Modal rejected the credentials. Check the token ID and secret."}
        if provider == "runpod" and not cfg.experimental_runpod:
            raise HTTPException(404, "RunPod support is coming in v1.1.")
        if provider == "runpod":
            key = store.get_secret("runpod_api_key")
            if not key:
                return {"ok": False, "detail": "No RunPod API key saved."}
            try:
                from byollm_trainer.runners.runpod_runner import RunPodClient

                n = len(RunPodClient(key).gpu_catalog())
                runpod_live["at"] = 0.0  # refresh prices on next use
                return {"ok": True, "detail": f"Connected. {n} GPU types available to your account."}
            except Exception as e:  # noqa: BLE001
                return {"ok": False, "detail": str(e)[:300]}
        if provider == "huggingface":
            token = store.get_secret("hf_token")
            if not token:
                return {"ok": False, "detail": "No Hugging Face token saved."}
            try:
                from huggingface_hub import whoami

                return {"ok": True, "detail": f"Signed in as {whoami(token=token)['name']}."}
            except Exception as e:  # noqa: BLE001
                return {"ok": False, "detail": f"Token rejected: {type(e).__name__}"}
        raise HTTPException(404, "Unknown provider")

    # ------------------------------------------------------------------ datasets

    @app.get("/api/datasets")
    def list_datasets():
        rows = store.query("SELECT id, name, size_bytes, created, report FROM datasets ORDER BY created DESC")
        for r in rows:
            rep = json.loads(r.pop("report")) if r["report"] else {}
            r.update(ok=rep.get("ok"), format=rep.get("format"), usable_rows=rep.get("usable_rows"),
                     task=rep.get("task", "text_sft"))
        return rows

    @app.post("/api/datasets")
    async def upload_dataset(file: UploadFile = File(...), name: str | None = Form(None)):
        filename = _safe_name(file.filename or "data.jsonl")
        if Path(filename).suffix.lower() not in ALLOWED_EXT:
            raise HTTPException(400, f"Unsupported file type. Use {', '.join(sorted(ALLOWED_EXT))}.")
        ds_id = store.new_id("ds")
        folder = cfg.data_dir / "datasets" / ds_id
        folder.mkdir(parents=True)
        path = folder / filename
        size = 0
        with path.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD:
                    out.close()
                    shutil.rmtree(folder, ignore_errors=True)
                    raise HTTPException(413, "File is larger than 2 GB.")
                out.write(chunk)
        report, preview = _validate(path)
        store.execute("INSERT INTO datasets (id, name, path, size_bytes, created, report) VALUES (?,?,?,?,?,?)",
                      (ds_id, name or filename, str(path), size, time.time(), json.dumps(report)))
        return {"id": ds_id, "name": name or filename, "size_bytes": size, "report": report, "preview": preview}

    @app.get("/api/datasets/{dataset_id}")
    def dataset_detail(dataset_id: str):
        d = get_dataset(dataset_id)
        _, preview = _validate(Path(d["path"]))
        return {**{k: d[k] for k in ("id", "name", "size_bytes", "created", "report")}, "preview": preview}

    @app.get("/api/datasets/{dataset_id}/image")
    def dataset_image(dataset_id: str, path: str):
        d = get_dataset(dataset_id)
        if not d["path"].lower().endswith(".zip"):
            raise HTTPException(404, "Not an image dataset")
        root = open_dataset_root(d["path"]).resolve()
        target = (root / path).resolve()
        if root not in target.parents or target.suffix.lower() not in IMAGE_MIME or not target.is_file():
            raise HTTPException(404, "Image not found")
        return FileResponse(target, media_type=IMAGE_MIME[target.suffix.lower()],
                            headers={"Cache-Control": "private, max-age=3600"})

    @app.delete("/api/datasets/{dataset_id}")
    def delete_dataset(dataset_id: str):
        d = get_dataset(dataset_id)
        playground.forget_dataset(d["path"])
        shutil.rmtree(Path(d["path"]).parent, ignore_errors=True)
        store.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
        return {"ok": True}

    # ------------------------------------------------------------------ plan & jobs

    @app.post("/api/plan")
    def plan(draft: Draft):
        return make_plan(draft)

    @app.post("/api/jobs")
    def launch(req: LaunchRequest):
        result = make_plan(req.draft)
        plan_, token = result["plan"], result["approval_token"]
        if plan_["verdict"] == "no" and not req.force:
            return JSONResponse(status_code=409, content={**result, "reason": "will_not_fit"})
        if plan_["needs_approval"] and req.approval_token != token:
            return JSONResponse(status_code=409, content={**result, "reason": "approval_required"})
        job_id = store.new_id("job")
        spec = build_spec(req.draft, job_id)
        store.execute(
            "INSERT INTO jobs (id, name, dataset_id, spec, plan, state, created, updated) VALUES (?,?,?,?,?,?,?,?)",
            (job_id, req.draft.name or f"{spec.base_model.split('/')[-1]} · {spec.method}", req.draft.dataset_id,
             spec.model_dump_json(), json.dumps(plan_), "queued", time.time(), time.time()),
        )
        jobs.start(job_id, spec)
        return {"id": job_id}

    @app.get("/api/jobs")
    def list_jobs():
        rows = store.query("SELECT id, name, dataset_id, spec, state, error, summary, created, updated "
                           "FROM jobs ORDER BY created DESC")
        for r in rows:
            spec = json.loads(r.pop("spec"))
            r.update(base_model=spec["base_model"], method=spec["method"], task=spec.get("task", "text_sft"),
                     backend=spec["compute"]["backend"],
                     gpu=spec["compute"].get("gpu"), summary=json.loads(r["summary"]) if r["summary"] else None)
        return rows

    @app.get("/api/jobs/{job_id}")
    def job_detail(job_id: str):
        rows = store.query("SELECT * FROM jobs WHERE id = ?", (job_id,))
        if not rows:
            raise HTTPException(404, "Job not found")
        j = rows[0]
        for k in ("spec", "plan", "summary", "remote"):
            j[k] = json.loads(j[k]) if j[k] else None
        return j

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        job_detail(job_id)
        return {"cancelled": jobs.cancel(job_id)}

    @app.get("/api/jobs/{job_id}/events")
    async def job_events(job_id: str, after: int = 0):
        job_detail(job_id)
        queue = jobs.subscribe(job_id)

        async def stream():
            last = after
            try:
                for ev in jobs.events(job_id, after):
                    last = ev["seq"]
                    yield f"data: {json.dumps(ev)}\n\n"
                while True:
                    if (job_detail(job_id)["state"] in TERMINAL) and queue.empty():
                        yield "event: end\ndata: {}\n\n"
                        return
                    try:
                        ev = await asyncio.wait_for(queue.get(), timeout=15)
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
                        continue
                    if ev["seq"] > last:
                        last = ev["seq"]
                        yield f"data: {json.dumps(ev)}\n\n"
            finally:
                jobs.unsubscribe(job_id, queue)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/jobs/{job_id}/download")
    def download(job_id: str, kind: str = "adapter"):
        job = job_detail(job_id)
        if job["state"] != "succeeded":
            raise HTTPException(409, "The job has not finished successfully.")
        if kind not in ("adapter", "model", "merged"):
            raise HTTPException(400, "kind must be adapter, model or merged")
        folder = Path(job["spec"]["output"]["uri"]) / kind
        if not folder.is_dir():
            raise HTTPException(404, f"No {kind} for this job.")
        archive = shutil.make_archive(str(folder.parent / f"{job_id}-{kind}"), "zip", folder)
        return FileResponse(archive, filename=f"{job_id}-{kind}.zip", media_type="application/zip")

    # ------------------------------------------------------------------ playground

    def finished_job(job_id: str) -> dict[str, Any]:
        job = job_detail(job_id)
        if job["state"] != "succeeded":
            raise HTTPException(409, "The playground opens once the run has succeeded.")
        return job

    @app.get("/api/jobs/{job_id}/samples")
    def samples(job_id: str, n: int = 6):
        job = finished_job(job_id)
        try:
            if job["spec"].get("task", "text_sft") != "text_sft":
                return vision_samples(job, min(max(n, 1), 24))
            return held_out_samples(job["spec"], min(max(n, 1), 20))
        except DataError as e:
            raise HTTPException(422, f"Could not read the dataset: {e}") from e

    def vision_samples(job: dict[str, Any], n: int) -> list[dict[str, Any]]:
        spec = job["spec"]
        d = spec["dataset"]
        train, evals, _ = prepare_images(d["uri"], spec["task"], d.get("eval_split", 0.1),
                                         spec["train"].get("seed", 42), d.get("system_prompt"))
        pool, held_out = (evals, True) if evals else (train, False)
        root = open_dataset_root(d["uri"])
        out = []
        for item in image_preview(pool, root, n):
            msgs = item["messages"] or []
            out.append({"row": item["row"], "held_out": held_out, "image": item["image"],
                        "label": item["label"],
                        "messages": msgs[:-1] if msgs else None,
                        "reference": msgs[-1]["content"] if msgs else item["label"]})
        return out

    @app.post("/api/jobs/{job_id}/vision")
    def vision_try(job_id: str, req: VisionChatRequest):
        import base64
        import io

        job = finished_job(job_id)
        spec = job["spec"]
        if spec.get("task", "text_sft") == "text_sft":
            raise HTTPException(400, "This run is a text model: use the chat playground.")
        if problem := Playground.check_size(job):
            raise HTTPException(422, problem)
        if req.image_b64:
            from PIL import Image

            raw = base64.b64decode(req.image_b64.split(",", 1)[-1], validate=False)
            if len(raw) > MAX_PLAYGROUND_IMAGE:
                raise HTTPException(413, "Image is larger than 10 MB.")
            try:
                image = Image.open(io.BytesIO(raw))
                image.load()
            except Exception as e:  # noqa: BLE001
                raise HTTPException(400, f"Could not read the image: {type(e).__name__}") from e
            sample = None
        elif req.sample_row is not None:
            sample = next((s for s in vision_samples(job, 1000) if s["row"] == req.sample_row), None)
            if sample is None:
                raise HTTPException(404, "Sample not found")
            image = open_dataset_root(spec["dataset"]["uri"]) / sample["image"]
        else:
            raise HTTPException(400, "Send an image or pick a sample.")
        try:
            if spec["task"] == "image_cls":
                return playground.classify(job, image)
            msgs = sample["messages"] if (sample and not req.prompt) else [
                {"role": "user", "content": req.prompt or "Describe this image."}]
            return playground.vision_answer(job, image, msgs, req.variant, req.max_new_tokens)
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001
            raise HTTPException(500, f"{type(e).__name__}: {e}") from e

    @app.post("/api/jobs/{job_id}/chat")
    def chat(job_id: str, req: ChatRequest):
        job = finished_job(job_id)
        if job["spec"].get("task", "text_sft") != "text_sft":
            raise HTTPException(400, "This is a vision run: use the image playground.")
        if problem := Playground.check_size(job):
            raise HTTPException(422, problem)
        msgs = [m for m in req.messages if m.get("role") in ("system", "user", "assistant") and m.get("content")]
        if not msgs or msgs[-1]["role"] != "user":
            raise HTTPException(400, "The conversation must end with a user message.")

        def stream():
            try:
                yield from playground.stream(job, msgs, req.variant, req.max_new_tokens, req.temperature)
            except Exception as e:  # noqa: BLE001 - shown in the UI
                yield f"data: {json.dumps({'type': 'error', 'message': f'{type(e).__name__}: {e}'})}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ------------------------------------------------------------------ export

    @app.get("/api/jobs/{job_id}/export")
    def export_status(job_id: str):
        return exporter.status(finished_job(job_id))

    @app.post("/api/jobs/{job_id}/export")
    def export_start(job_id: str, req: ExportRequest):
        job = finished_job(job_id)
        try:
            exporter.start(job, req.action, req.kind, req.repo_id, req.private)
        except (ValueError, RuntimeError) as e:
            raise HTTPException(409 if isinstance(e, RuntimeError) else 422, str(e)) from e
        return exporter.status(job)

    # ------------------------------------------------------------------ web UI

    web_dir = Path(os.environ.get("BYOLLM_WEB_DIR", Path(__file__).resolve().parents[2] / "web" / "dist"))
    if web_dir.is_dir():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")

    return app


# --------------------------------------------------------------------------- utils


def _safe_name(name: str) -> str:
    name = Path(name).name  # strip any directories (no path traversal)
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)[:120] or "data.jsonl"


def _validate(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if path.suffix.lower() == ".zip":
        try:
            train, evals, report = prepare_images(str(path))
        except DataError as e:
            return (e.report.to_dict() if e.report else {"ok": False, "errors": [str(e)]}), []
        return report.to_dict(), image_preview(train + evals, open_dataset_root(path), 12)
    try:
        train, evals, report = prepare(str(path))
    except DataError as e:
        return (e.report.to_dict() if e.report else {"ok": False, "errors": [str(e)]}), []
    preview = [{"row": ex.row, "messages": ex.messages, "text": ex.text, "split": ex.split}
               for ex in sorted(train + evals, key=lambda e: e.row)[:5]]
    return report.to_dict(), preview


def _local_vram() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
    except Exception:  # noqa: BLE001
        pass
    return None


def _machine_modal_login() -> bool:
    if os.environ.get("MODAL_TOKEN_ID"):
        return True
    return (Path.home() / ".modal.toml").exists()


def _model_error(model: str, e: BaseException) -> str:
    text = f"{type(e).__name__}: {e}"
    if "gated" in text.lower() or "401" in text or "403" in text:
        return (f"'{model}' is gated. Accept its license on huggingface.co and add a Hugging Face token in "
                "Settings.")
    if "not a valid model identifier" in text or "404" in text or "Repository Not Found" in text:
        return f"Model '{model}' was not found on Hugging Face."
    return f"Could not load '{model}': {text[:300]}"


def cli() -> None:
    import argparse

    import uvicorn

    p = argparse.ArgumentParser(prog="byollm")
    p.add_argument("command", nargs="?", default="up", choices=["up"])
    a = p.parse_args()
    cfg = Config.from_env()
    cfg.check_exposure()
    print(f"Build Your LLM → http://{'localhost' if cfg.host == '127.0.0.1' else cfg.host}:{cfg.port}")
    uvicorn.run(create_app(cfg), host=cfg.host, port=cfg.port, log_level="warning")


app = None  # created by cli() or tests; `uvicorn byollm_server.main:create_app --factory` also works
