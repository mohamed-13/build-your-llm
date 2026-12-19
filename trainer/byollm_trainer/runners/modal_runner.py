"""Run a JobSpec on the user's own Modal account (SPEC.md §3.2).

Flow: validate data locally -> upload dataset to the user's Modal Volume ("byollm")
-> launch the trainer on a GPU -> stream events back over an ephemeral modal.Queue
-> download the adapter + reports into spec.output.uri.

Credentials come from the user's Modal setup (`modal token new`, or the
MODAL_TOKEN_ID / MODAL_TOKEN_SECRET environment variables). A Hugging Face token,
if present in HF_TOKEN, is passed to the container for gated models.
"""

from __future__ import annotations

import importlib.metadata as md
import os
import queue as std_queue
import time
from pathlib import Path, PurePosixPath
from typing import Any

import modal

from ..data import DataError, validate_spec_data
from ..events import Emitter, Sink
from ..spec import JobSpec

VOLUME_NAME = "byollm"
MOUNT = "/vol"
PYTHON = "3.11"


def _pin(pkg: str) -> str:
    """Pin cloud packages to the versions tested locally (minus local tags like '+cpu')."""
    try:
        return f"{pkg}=={md.version(pkg).split('+')[0]}"
    except md.PackageNotFoundError:
        return pkg


image = (
    modal.Image.debian_slim(python_version=PYTHON)
    .uv_pip_install(
        *[_pin(p) for p in ("torch", "transformers", "peft", "accelerate", "datasets", "pydantic", "pyarrow",
                                    "pillow")],
        "bitsandbytes>=0.44",
    )
    .env({
        "HF_HOME": f"{MOUNT}/hf-cache",  # models are cached in the user's volume across runs
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_python_source("byollm_trainer")
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
app = modal.App("byollm-trainer")


@app.function(image=image, volumes={MOUNT: volume}, timeout=60 * 60)
def train_remote(spec_json: str, queue: modal.Queue) -> dict[str, Any]:
    from byollm_trainer.spec import JobSpec as _JobSpec
    from byollm_trainer.train import run

    try:
        return run(_JobSpec.model_validate_json(spec_json), queue.put)
    finally:
        volume.commit()


# --------------------------------------------------------------------------- client side


def _remote_paths(spec: JobSpec) -> tuple[str, PurePosixPath, PurePosixPath]:
    local = Path(spec.dataset.uri)
    vol_dataset = PurePosixPath("/datasets") / spec.job_id / local.name
    vol_run = PurePosixPath("/runs") / spec.job_id
    return local.as_posix(), vol_dataset, vol_run


def run_on_modal(spec: JobSpec, sink: Sink, poll_s: float = 1.0) -> dict[str, Any]:
    em = Emitter(sink)
    if spec.compute.gpu is None:
        raise ValueError("compute.gpu must be set for Modal (e.g. 'T4', 'L4', 'A10G', 'A100').")

    # 1. Validate locally first: never pay for a GPU to discover bad data.
    if not spec.dataset.uri.startswith("hf://"):
        try:
            report = validate_spec_data(spec)
        except DataError as e:
            if e.report is not None:
                em.report("data", e.report.to_dict())
            em.status("failed", error=str(e), kind="data")
            raise

    # 2. Stage the dataset in the user's volume.
    em.status("staging")
    remote_spec = spec.model_copy(deep=True)
    vol_run = PurePosixPath("/runs") / spec.job_id
    if not spec.dataset.uri.startswith("hf://"):
        local, vol_dataset, vol_run = _remote_paths(spec)
        with volume.batch_upload(force=True) as batch:
            batch.put_file(local, str(vol_dataset))
        remote_spec.dataset.uri = f"{MOUNT}{vol_dataset}"
    remote_spec.output.uri = f"{MOUNT}{vol_run}"
    remote_spec.compute.backend = "local"  # inside the container it is a local run

    secrets = [modal.Secret.from_dict({"HF_TOKEN": os.environ["HF_TOKEN"]})] if os.environ.get("HF_TOKEN") else []
    fn = train_remote.with_options(gpu=spec.compute.gpu, timeout=spec.compute.timeout_min * 60, secrets=secrets)

    # 3. Launch and stream events.
    em.status("provisioning", gpu=spec.compute.gpu)
    summary: dict[str, Any] | None = None
    held: list[dict[str, Any]] = []

    def gate(event: dict[str, Any]) -> None:
        """Hold back 'succeeded' until the results are downloaded to this machine."""
        if event.get("type") == "status" and event.get("state") == "succeeded":
            held.append(event)
        else:
            sink(event)

    with app.run(), modal.Queue.ephemeral() as queue:
        call = fn.spawn(remote_spec.model_dump_json(), queue)
        em.remote("modal", call_id=call.object_id, volume=VOLUME_NAME, run_dir=str(vol_run))
        try:
            summary = _pump(call, queue, gate, poll_s)
        except KeyboardInterrupt:
            call.cancel(terminate_containers=True)
            em.status("cancelled")
            raise

    # 4. Bring the results home.
    if summary is not None:
        dest = Path(spec.output.uri)
        _download_dir(str(vol_run), dest)
        em.log(f"downloaded results to {dest.as_posix()}")
    for event in held:
        sink(event)
    return summary or {}


def _pump(call, queue, sink: Sink, poll_s: float) -> dict[str, Any] | None:
    """Forward remote events until the function finishes; then drain what is left."""
    while True:
        for event in _get_many(queue, block=True, timeout=poll_s):
            sink(event)
        try:
            result = call.get(timeout=0)
        except (TimeoutError, modal.exception.TimeoutError, modal.exception.OutputExpiredError):
            continue
        except Exception:
            _drain(queue, sink)  # the remote side already emitted a 'failed' event
            raise
        _drain(queue, sink)
        return result


def _drain(queue, sink: Sink) -> None:
    time.sleep(0.2)
    while batch := _get_many(queue, block=False):
        for event in batch:
            sink(event)


def _get_many(queue, block: bool, timeout: float | None = None) -> list:
    """modal.Queue raises queue.Empty when nothing arrives in time; treat that as no events."""
    try:
        return queue.get_many(100, block=block, timeout=timeout) or []
    except std_queue.Empty:
        return []


def _download_dir(remote_dir: str, dest: Path) -> None:
    from modal.volume import FileEntryType

    for entry in volume.listdir(remote_dir, recursive=True):
        if entry.type != FileEntryType.FILE or "/checkpoints/" in entry.path:
            continue
        rel = PurePosixPath(entry.path.lstrip("/")).relative_to(remote_dir.lstrip("/"))
        target = dest / Path(*rel.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as f:
            for chunk in volume.read_file(entry.path):
                f.write(chunk)
