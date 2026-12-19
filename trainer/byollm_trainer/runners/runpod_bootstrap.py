"""Runs INSIDE the user's RunPod pod. Standard library only: it starts before anything is installed.

The local app talks to it through RunPod's HTTPS proxy (https://<pod>-8000.proxy.runpod.net).
Every request must carry the per-job token. All calls are short (the proxy cuts requests at
100 s), so training runs in the background and the app polls for events.

    GET  /health                     -> {"ok": true, "state": ...}
    PUT  /upload/<name>              -> body saved to WORK/in/<name>
    POST /start   {"deps": [...]}    -> install deps, then run the trainer in the background
    GET  /events?after=N             -> {"events": [...], "next": M, "done": bool}
    GET  /files                      -> [{"path", "size"}] under WORK/out (no checkpoints)
    GET  /file?path=P&offset=O&length=L -> raw bytes (chunked downloads)
    GET  /log                        -> tail of the trainer's stderr (for failures)
"""

import hmac
import json
import os
import subprocess
import sys
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

WORK = Path(os.environ.get("BYOLLM_WORK", "/work"))
TOKEN = os.environ.get("BYOLLM_TOKEN", "")
PORT = int(os.environ.get("BYOLLM_PORT", "8000"))
PYTHON = os.environ.get("BYOLLM_PYTHON", sys.executable)
MAX_CHUNK = 64 * 1024 * 1024

STATE = {"state": "waiting_for_upload", "code": None}
EVENTS = WORK / "events.jsonl"
LOCK = threading.Lock()


def note(msg, level="info", type_="log", **extra):
    """Bootstrap-side events share the trainer's events file, so the app sees one stream."""
    with LOCK, EVENTS.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"type": type_, "ts": round(time.time(), 3), "level": level, "msg": msg, **extra}) + "\n")


def run_job(deps):
    try:
        STATE["state"] = "installing"
        if deps:
            note(f"installing {len(deps)} packages on the pod (first run takes a few minutes)")
            subprocess.run([PYTHON, "-m", "pip", "install", "-q", "uv"], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            r = subprocess.run([PYTHON, "-m", "uv", "pip", "install", "--system", "-q", *deps],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if r.returncode != 0:
                raise RuntimeError("package install failed: " + r.stderr[-1500:])
            note("packages installed")
        src = WORK / "src"
        with zipfile.ZipFile(WORK / "in" / "trainer.zip") as z:
            z.extractall(src)
        STATE["state"] = "running"
        env = {**os.environ, "PYTHONPATH": str(src), "PYTHONUNBUFFERED": "1"}
        env.pop("BYOLLM_TOKEN", None)
        with (WORK / "trainer.log").open("w", encoding="utf-8") as log:
            code = subprocess.call(
                [PYTHON, "-m", "byollm_trainer.cli", "train", "--spec", str(WORK / "in" / "spec.json"),
                 "--events-file", str(EVENTS)],
                stdout=subprocess.DEVNULL, stderr=log, env=env, cwd=str(WORK),
            )
        STATE.update(state="finished", code=code)
    except Exception as e:  # noqa: BLE001 - reported to the app as a failed status
        note(f"{type(e).__name__}: {e}", "error", type_="status", state="failed", error=f"Pod setup failed: {e}")
        STATE.update(state="finished", code=1)
    note("trainer exited", type_="exit", code=STATE["code"])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep the pod's log quiet
        pass

    def _auth(self):
        if TOKEN and hmac.compare_digest(self.headers.get("X-Byollm-Token", ""), TOKEN):
            return True
        self._send(401, {"error": "unauthorized"})
        return False

    def _send(self, code, obj=None, raw=None):
        body = raw if raw is not None else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/octet-stream" if raw is not None else "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _out_path(self, rel):
        root = (WORK / "out").resolve()
        p = (root / rel).resolve()
        if root not in p.parents and p != root:
            raise ValueError("path outside output folder")
        return p

    def do_GET(self):  # noqa: N802
        if not self._auth():
            return
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == "/health":
            return self._send(200, {"ok": True, **STATE})
        if url.path == "/events":
            after = int(q.get("after", 0))
            lines = EVENTS.read_text(encoding="utf-8").splitlines() if EVENTS.exists() else []
            events = [json.loads(l) for l in lines[after:after + 500] if l.strip()]
            nxt = after + len(events)
            return self._send(200, {"events": events, "next": nxt,
                                    "done": STATE["state"] == "finished" and nxt >= len(lines)})
        if url.path == "/files":
            root = WORK / "out"
            files = [{"path": p.relative_to(root).as_posix(), "size": p.stat().st_size}
                     for p in sorted(root.rglob("*")) if p.is_file() and "checkpoints" not in p.parts] \
                if root.exists() else []
            return self._send(200, files)
        if url.path == "/file":
            try:
                p = self._out_path(q["path"])
                offset, length = int(q.get("offset", 0)), min(int(q.get("length", MAX_CHUNK)), MAX_CHUNK)
                with p.open("rb") as f:
                    f.seek(offset)
                    return self._send(200, raw=f.read(length))
            except (KeyError, ValueError, OSError) as e:
                return self._send(400, {"error": str(e)})
        if url.path == "/log":
            log = WORK / "trainer.log"
            return self._send(200, {"tail": log.read_text(encoding="utf-8", errors="replace")[-6000:]
                                    if log.exists() else ""})
        self._send(404, {"error": "not found"})

    def do_PUT(self):  # noqa: N802
        if not self._auth():
            return
        name = urlparse(self.path).path.removeprefix("/upload/")
        if not name or "/" in name or "\\" in name or name.startswith("."):
            return self._send(400, {"error": "bad name"})
        length = int(self.headers.get("Content-Length", 0))
        dest = WORK / "in" / name
        with dest.open("wb") as f:
            left = length
            while left > 0:
                chunk = self.rfile.read(min(left, 1024 * 1024))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        self._send(200, {"saved": name, "bytes": length})

    def do_POST(self):  # noqa: N802
        if not self._auth():
            return
        if urlparse(self.path).path != "/start":
            return self._send(404, {"error": "not found"})
        if STATE["state"] != "waiting_for_upload":
            return self._send(409, {"error": f"already {STATE['state']}"})
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        STATE["state"] = "starting"
        threading.Thread(target=run_job, args=(body.get("deps", []),), daemon=True).start()
        self._send(200, {"started": True})


def main():
    if not TOKEN:
        sys.exit("BYOLLM_TOKEN is required")
    (WORK / "in").mkdir(parents=True, exist_ok=True)
    (WORK / "out").mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"byollm bootstrap listening on {PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
