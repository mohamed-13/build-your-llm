"""Job supervisor: runs the trainer as a subprocess and turns its JSON events into
database rows and live Server-Sent-Event streams.

A subprocess (rather than in-process training) keeps PyTorch out of the web server,
lets us cancel cleanly, and is exactly what the self-hosted agent will do later.
Reader threads are used instead of asyncio subprocesses because they behave the
same on Windows, macOS and Linux.
"""

from __future__ import annotations

from byollm_trainer.events import finite

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from byollm_trainer.spec import JobSpec

from .store import Store

TERMINAL = {"succeeded", "failed", "cancelled"}


class JobManager:
    def __init__(self, store: Store):
        self.store = store
        self.procs: dict[str, subprocess.Popen] = {}
        self.subscribers: dict[str, set[asyncio.Queue]] = {}
        self.loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop

    def recover_after_restart(self) -> None:
        """Jobs that were running when the app stopped can't be re-attached yet (planned)."""
        for job in self.store.query("SELECT id, state FROM jobs"):
            if job["state"] not in TERMINAL:
                self._set_state(job["id"], "failed",
                                error="The app was restarted while this job was running. A cloud job may "
                                      "still be running: check your Modal dashboard.")

    # ------------------------------------------------------------------ launching

    def start(self, job_id: str, spec: JobSpec) -> None:
        run_dir = self.store.cfg.data_dir / "runs" / job_id
        run_dir.mkdir(parents=True, exist_ok=True)
        spec_path = run_dir / "jobspec.request.json"
        spec_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")

        command = {"modal": "modal", "runpod": "runpod"}.get(spec.compute.backend, "train")
        cmd = [sys.executable, "-m", "byollm_trainer.cli", command, "--spec", str(spec_path)]
        env = {**os.environ, **self.store.compute_env(), "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        stderr = open(run_dir / "trainer.log", "w", encoding="utf-8")
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=stderr, env=env, cwd=str(self.store.cfg.data_dir),
            text=True, encoding="utf-8", bufsize=1,
        )
        self.procs[job_id] = proc
        self._set_state(job_id, "queued")
        threading.Thread(target=self._read, args=(job_id, proc, stderr, run_dir), daemon=True).start()

    def _read(self, job_id: str, proc: subprocess.Popen, stderr_file, run_dir: Path) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                event = {"type": "log", "level": "info", "msg": line, "ts": time.time()}
            self.record(job_id, event)
        code = proc.wait()
        stderr_file.close()
        self.procs.pop(job_id, None)
        state = self._state(job_id)
        if state not in TERMINAL:
            tail = _tail(run_dir / "trainer.log")
            self.record(job_id, {"type": "status", "state": "failed", "ts": time.time(),
                                 "error": f"Trainer exited with code {code}.", "raw": tail})

    # ------------------------------------------------------------------ events

    def record(self, job_id: str, event: dict[str, Any]) -> None:
        event = finite(event)  # NaN / inf are not valid JSON for the browser
        with self._lock:
            seq = self.store.query("SELECT COALESCE(MAX(seq), 0) + 1 AS n FROM events WHERE job_id = ?",
                                   (job_id,))[0]["n"]
            event = {**event, "seq": seq}
            self.store.execute("INSERT INTO events (job_id, seq, body) VALUES (?, ?, ?)",
                               (job_id, seq, json.dumps(event, default=str)))
        if event.get("type") == "status":
            self._set_state(job_id, event["state"], error=event.get("error"), summary=event.get("summary"))
        elif event.get("type") == "remote":
            self.store.execute("UPDATE jobs SET remote = ? WHERE id = ?", (json.dumps(event), job_id))
        self._publish(job_id, event)

    def _publish(self, job_id: str, event: dict[str, Any]) -> None:
        if not self.loop:
            return
        for q in list(self.subscribers.get(job_id, ())):
            self.loop.call_soon_threadsafe(q.put_nowait, event)

    def subscribe(self, job_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self.subscribers.setdefault(job_id, set()).add(q)
        return q

    def unsubscribe(self, job_id: str, q: asyncio.Queue) -> None:
        self.subscribers.get(job_id, set()).discard(q)

    def events(self, job_id: str, after: int = 0) -> list[dict[str, Any]]:
        rows = self.store.query("SELECT body FROM events WHERE job_id = ? AND seq > ? ORDER BY seq",
                                (job_id, after))
        return [json.loads(r["body"]) for r in rows]

    # ------------------------------------------------------------------ state

    def _state(self, job_id: str) -> str | None:
        rows = self.store.query("SELECT state FROM jobs WHERE id = ?", (job_id,))
        return rows[0]["state"] if rows else None

    def _set_state(self, job_id: str, state: str, error: str | None = None, summary: Any = None) -> None:
        self.store.execute(
            "UPDATE jobs SET state = ?, error = COALESCE(?, error), summary = COALESCE(?, summary), updated = ? "
            "WHERE id = ?",
            (state, error, json.dumps(summary) if summary is not None else None, time.time(), job_id),
        )

    # ------------------------------------------------------------------ cancel

    def cancel(self, job_id: str) -> bool:
        if self._state(job_id) in TERMINAL:
            return False
        rows = self.store.query("SELECT remote FROM jobs WHERE id = ?", (job_id,))
        remote = json.loads(rows[0]["remote"]) if rows and rows[0]["remote"] else None
        if remote and remote.get("backend") == "runpod":
            # Terminate the pod first, so billing stops even if the runner process is gone.
            from byollm_trainer.runners.runpod_runner import RunPodClient

            try:
                RunPodClient(self.store.get_secret("runpod_api_key") or os.environ.get("RUNPOD_API_KEY", "")) \
                    .terminate(remote["pod_id"])
            except Exception as e:  # noqa: BLE001
                self.record(job_id, {"type": "log", "level": "error", "ts": time.time(),
                                     "msg": f"Could not terminate pod {remote['pod_id']}: {e}. Stop it in the "
                                            "RunPod console (it also auto-stops at its deadline)."})
        if remote and remote.get("backend") == "modal":
            # Stop the GPU container first, so the user stops paying even if our process is gone.
            subprocess.run(
                [sys.executable, "-c",
                 "import modal,sys; modal.FunctionCall.from_id(sys.argv[1]).cancel(terminate_containers=True)",
                 remote["call_id"]],
                env={**os.environ, **self.store.compute_env()}, capture_output=True, timeout=60,
            )
        proc = self.procs.get(job_id)
        if proc and proc.poll() is None:
            proc.terminate()
        self.record(job_id, {"type": "status", "state": "cancelled", "ts": time.time()})
        return True


def _tail(path: Path, lines: int = 25) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(l for l in text if "symlink" not in l.lower())[-4000:] if text else ""
