"""Background export tasks for a finished run: merge the adapter, push to Hugging Face."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from byollm_trainer.export import CPU_MERGE_MAX_PARAMS_B, load_json, merge_adapter, model_card, push_folder


class Exporter:
    def __init__(self, hf_token_getter):
        self.tasks: dict[str, dict[str, Any]] = {}
        self._token = hf_token_getter
        self._lock = threading.Lock()

    def status(self, job: dict[str, Any]) -> dict[str, Any]:
        out = Path(job["spec"]["output"]["uri"])
        return {
            "task": self.tasks.get(job["id"]),
            "available": {k: (out / k).is_dir() for k in ("adapter", "merged", "model")},
            "hf_token": self._token() is not None,
        }

    def start(self, job: dict[str, Any], action: str, kind: str | None = None, repo_id: str | None = None,
              private: bool = True) -> dict[str, Any]:
        with self._lock:
            cur = self.tasks.get(job["id"])
            if cur and cur["state"] == "running":
                raise RuntimeError("An export is already running for this run.")
            spec = job["spec"]
            out = Path(spec["output"]["uri"])
            if action == "merge":
                if spec["method"] == "full":
                    raise ValueError("Full fine-tuning already produced a standalone model; nothing to merge.")
                params_b = (job.get("plan") or {}).get("model", {}).get("params_b") or 0
                import torch

                if not torch.cuda.is_available() and params_b > CPU_MERGE_MAX_PARAMS_B:
                    raise ValueError(f"Merging a {params_b}B model needs more memory than a CPU merge allows "
                                     f"({CPU_MERGE_MAX_PARAMS_B}B). Push the adapter instead: it loads on top of "
                                     "the base model.")
                fn = lambda: self._merge(spec, out)  # noqa: E731
                label = "Merging adapter into the base model"
            elif action == "push":
                token = self._token()
                if not token:
                    raise ValueError("Add a Hugging Face token (with write access) in Settings first.")
                kind = kind or ("model" if spec["method"] == "full" else "adapter")
                if not (out / kind).is_dir():
                    raise ValueError(f"No {kind} to push. Build the merged model first." if kind == "merged"
                                     else f"No {kind} for this run.")
                if not repo_id:
                    raise ValueError("Choose a repository name like 'username/model-name'.")
                fn = lambda: self._push(spec, out, kind, repo_id, token, private)  # noqa: E731
                label = f"Uploading {kind} to {repo_id} ({'private' if private else 'public'})"
            else:
                raise ValueError("Unknown export action.")
            task = {"action": action, "kind": kind, "state": "running", "message": label,
                    "url": None, "started": time.time(), "finished": None}
            self.tasks[job["id"]] = task

        def work():
            try:
                result = fn()
                task.update(state="done", url=result, message=f"{label}: done.")
            except Exception as e:  # noqa: BLE001 - shown in the UI
                task.update(state="failed", message=f"{label} failed: {type(e).__name__}: {e}")
            task["finished"] = time.time()

        threading.Thread(target=work, daemon=True).start()
        return task

    def _merge(self, spec: dict[str, Any], out: Path) -> None:
        merge_adapter(spec["base_model"], out / "adapter", out / "merged", token=self._token(),
                      trust_remote_code=spec.get("trust_remote_code", False), task=spec.get("task", "text_sft"))
        return None

    def _push(self, spec, out: Path, kind: str, repo_id: str, token: str, private: bool) -> str:
        card = model_card(spec, load_json(out / "summary.json"), load_json(out / "data_report.json"),
                          "adapter" if kind == "adapter" else "merged")
        return push_folder(out / kind, repo_id, token, card, private=private)
