"""Run a JobSpec on a GPU pod in the user's own RunPod account (SPEC.md §3.2).

Flow: validate data locally -> create a pod (python:3.11-slim + our stdlib bootstrap) ->
wait for its HTTPS proxy -> upload trainer code, dataset and spec -> start -> poll events ->
download results in chunks -> ALWAYS terminate the pod.

Two safety nets against paying for a forgotten pod: the `finally` block terminates it, and
the pod is created with `stopAt` (RunPod stops it server-side even if this machine dies).

API reference: RunPod API v2 (https://api.runpod.io/v2/openapi.json).
"""

from __future__ import annotations

import base64
import importlib.metadata as md
import io
import json
import os
import secrets
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from ..data import DataError, validate_spec_data
from ..events import Emitter, Sink
from ..spec import JobSpec

API = "https://api.runpod.io/v2"
IMAGE = "python:3.11-slim"          # CUDA comes with the PyTorch wheels; the host provides the driver
POD_PORT = 8000
POD_WORK = "/work"
READY_TIMEOUT_S = 15 * 60           # queueing + image pull + boot
CHUNK = 32 * 1024 * 1024            # stays well under the proxy's 100 s request limit
PACKAGE_DIR = Path(__file__).resolve().parents[1]  # byollm_trainer/


class RunPodError(RuntimeError):
    pass


# --------------------------------------------------------------------------- API client


class RunPodClient:
    def __init__(self, api_key: str, base: str = API):
        if not api_key:
            raise RunPodError("No RunPod API key. Add one in Settings.")
        self.key, self.base = api_key, base.rstrip("/")

    def _call(self, method: str, path: str, body: Any = None, timeout: float = 30) -> Any:
        req = urllib.request.Request(
            self.base + path, method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                     "User-Agent": "build-your-llm"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            if e.code in (401, 403):
                raise RunPodError(f"RunPod rejected the API key ({e.code}). Check it in Settings.") from e
            raise RunPodError(f"RunPod API {method} {path} failed ({e.code}): {detail}") from e

    def gpu_catalog(self) -> list[dict[str, Any]]:
        data = self._call("GET", "/catalog/gpus")
        return data.get("data", data) if isinstance(data, dict) else data

    def create_pod(self, body: dict[str, Any]) -> dict[str, Any]:
        return self._call("POST", "/pods", body)

    def get_pod(self, pod_id: str) -> dict[str, Any]:
        return self._call("GET", f"/pods/{pod_id}")

    def terminate(self, pod_id: str) -> None:
        try:
            self._call("DELETE", f"/pods/{pod_id}")
        except RunPodError as e:
            if "(404)" not in str(e):  # already gone is fine
                raise


def pod_url(pod_id: str) -> str:
    return f"https://{pod_id}-{POD_PORT}.proxy.runpod.net"


# --------------------------------------------------------------------------- pod protocol


class PodSession:
    """Talks to runpod_bootstrap.py inside the pod."""

    def __init__(self, url: str, token: str):
        self.url, self.token = url.rstrip("/"), token

    def _req(self, method: str, path: str, data: bytes | None = None, timeout: float = 90,
             content_type: str = "application/json") -> bytes:
        req = urllib.request.Request(self.url + path, method=method, data=data,
                                     headers={"X-Byollm-Token": self.token, "Content-Type": content_type,
                                              "User-Agent": "build-your-llm"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()

    def json(self, method: str, path: str, body: Any = None) -> Any:
        return json.loads(self._req(method, path, json.dumps(body).encode() if body is not None else None))

    def ready(self) -> bool:
        try:
            return bool(self.json("GET", "/health").get("ok"))
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def upload(self, name: str, data: bytes) -> None:
        self._req("PUT", f"/upload/{name}", data, timeout=600, content_type="application/octet-stream")

    def download_all(self, dest: Path) -> int:
        n = 0
        for f in self.json("GET", "/files"):
            target = dest / Path(*PurePosixPath(f["path"]).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("wb") as out:
                offset = 0
                while offset < f["size"]:
                    q = f"/file?path={urllib.request.quote(f['path'])}&offset={offset}&length={CHUNK}"
                    chunk = self._req("GET", q, timeout=95)
                    if not chunk:
                        raise RunPodError(f"Download of {f['path']} stopped at {offset} bytes")
                    out.write(chunk)
                    offset += len(chunk)
            n += 1
        return n


def trainer_zip() -> bytes:
    """The byollm_trainer package as a zip, so the pod runs exactly this version of the code."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in PACKAGE_DIR.rglob("*.py"):
            z.write(p, Path("byollm_trainer") / p.relative_to(PACKAGE_DIR))
    return buf.getvalue()


def pod_dependencies() -> list[str]:
    """The same versions as this machine (tested), with CUDA PyTorch from PyPI on the pod."""
    pins = []
    for pkg in ("torch", "transformers", "peft", "accelerate", "datasets", "pydantic", "pyarrow", "pillow"):
        try:
            pins.append(f"{pkg}=={md.version(pkg).split('+')[0]}")
        except md.PackageNotFoundError:
            pins.append(pkg)
    return pins + ["bitsandbytes>=0.44"]


def pod_request(spec: JobSpec, token: str, name: str) -> dict[str, Any]:
    bootstrap = (Path(__file__).with_name("runpod_bootstrap.py")).read_bytes()
    stop_at = datetime.now(timezone.utc) + timedelta(minutes=spec.compute.timeout_min + 20)
    env = {"BYOLLM_TOKEN": token, "BYOLLM_BOOTSTRAP": base64.b64encode(bootstrap).decode(),
           "BYOLLM_WORK": POD_WORK, "BYOLLM_PORT": str(POD_PORT)}
    if os.environ.get("HF_TOKEN"):
        env["HF_TOKEN"] = os.environ["HF_TOKEN"]
    return {
        "name": name,
        "image": IMAGE,
        "gpu": {"id": spec.compute.gpu, "count": 1},
        "cloud": spec.compute.cloud,
        "disk": 60,
        "ports": [f"{POD_PORT}/http"],
        "env": env,
        "entrypoint": ["bash", "-c", 'echo "$BYOLLM_BOOTSTRAP" | base64 -d > /boot.py && exec python /boot.py'],
        "stopAt": stop_at.isoformat(timespec="seconds"),
    }


# --------------------------------------------------------------------------- main entry


def run_on_runpod(spec: JobSpec, sink: Sink, api_key: str | None = None, client: RunPodClient | None = None,
                  url_for=pod_url, poll_s: float = 2.0) -> dict[str, Any]:
    em = Emitter(sink)
    if not spec.compute.gpu:
        raise ValueError("compute.gpu must be a RunPod GPU type id, e.g. 'NVIDIA L4'.")
    if spec.dataset.uri.startswith("hf://"):
        dataset_bytes, dataset_name = None, None
    else:
        try:
            validate_spec_data(spec)
        except DataError as e:
            if e.report is not None:
                em.report("data", e.report.to_dict())
            em.status("failed", error=str(e), kind="data")
            raise
        dataset_name = "data" + Path(spec.dataset.uri).suffix.lower()
        dataset_bytes = Path(spec.dataset.uri).read_bytes()

    client = client or RunPodClient(api_key or os.environ.get("RUNPOD_API_KEY", ""))
    token = secrets.token_urlsafe(32)
    em.status("provisioning", gpu=spec.compute.gpu)
    pod = client.create_pod(pod_request(spec, token, f"byollm-{spec.job_id}"[:60]))
    pod_id = pod.get("id")
    if not pod_id:
        raise RunPodError(f"RunPod did not return a pod id: {json.dumps(pod)[:300]}")
    em.remote("runpod", pod_id=pod_id, cost_per_hr=pod.get("cost"))
    em.log(f"pod {pod_id} created ({spec.compute.gpu}, ~${pod.get('cost', '?')}/hr); waiting for it to boot")

    summary: dict[str, Any] = {}
    try:
        session = PodSession(url_for(pod_id), token)
        _wait_ready(client, pod_id, session, em, poll_s)

        em.status("staging")
        remote = spec.model_copy(deep=True)
        if dataset_bytes is not None:
            session.upload(dataset_name, dataset_bytes)
            remote.dataset.uri = f"in/{dataset_name}"  # relative to the pod work dir
        remote.output.uri = "out"
        remote.compute.backend = "local"
        session.upload("spec.json", remote.model_dump_json().encode())
        session.upload("trainer.zip", trainer_zip())
        session.json("POST", "/start", {"deps": pod_dependencies()})

        succeeded = _pump(session, sink, poll_s)
        if succeeded:
            dest = Path(spec.output.uri)
            n = session.download_all(dest)
            em.log(f"downloaded {n} result files to {dest.as_posix()}")
            summary = succeeded.get("summary") or {}
            sink(succeeded)  # only now: the results are on this machine
        else:
            tail = session.json("GET", "/log").get("tail", "")
            if tail:
                em.log(tail[-3000:], "error")
    except KeyboardInterrupt:
        em.status("cancelled")
        raise
    finally:
        try:
            client.terminate(pod_id)
            em.log(f"pod {pod_id} terminated (billing stopped)")
        except Exception as e:  # noqa: BLE001
            em.log(f"COULD NOT TERMINATE pod {pod_id}: {e}. Stop it in the RunPod console; it auto-stops "
                   f"at its stopAt deadline.", "error")
    if not summary:
        raise RunPodError("Training on RunPod did not succeed (see the log above).")
    return summary


def _wait_ready(client: RunPodClient, pod_id: str, session: PodSession, em: Emitter, poll_s: float) -> None:
    deadline = time.time() + READY_TIMEOUT_S
    last = None
    while time.time() < deadline:
        status = (client.get_pod(pod_id) or {}).get("status")
        if status != last:
            em.log(f"pod status: {status}")
            last = status
        if status in ("ERROR", "TERMINATED", "EXITED"):
            raise RunPodError(f"The pod stopped while starting (status {status}).")
        if status == "RUNNING" and session.ready():
            em.log("pod is ready")
            return
        time.sleep(poll_s)
    raise RunPodError("The pod did not become ready within 15 minutes (no GPU capacity, or the image "
                      "failed to start). Try another GPU type or the other cloud tier.")


def _pump(session: PodSession, sink: Sink, poll_s: float) -> dict[str, Any] | None:
    """Forward pod events. Returns the held-back 'succeeded' event on success, None on failure."""
    after, succeeded, misses = 0, None, 0
    while True:
        try:
            page = session.json("GET", f"/events?after={after}")
            misses = 0
        except (urllib.error.URLError, OSError) as e:
            misses += 1
            if misses > 30:
                raise RunPodError(f"Lost contact with the pod: {e}") from e
            time.sleep(poll_s)
            continue
        for ev in page["events"]:
            if ev.get("type") == "exit":
                continue
            if ev.get("type") == "status" and ev.get("state") == "succeeded":
                succeeded = ev
                continue
            sink(ev)
        after = page["next"]
        if page["done"]:
            return succeeded
        if not page["events"]:
            time.sleep(poll_s)
