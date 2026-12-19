"""Local state: config, SQLite tables, and the encrypted secrets vault."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
# <repo>/data, whatever folder the app is started from (git-ignored).
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@dataclass
class Config:
    data_dir: Path
    host: str = "127.0.0.1"
    port: int = 3000
    admin_password: str | None = None
    # RunPod is planned for v1.1. The backend exists and is tested, but it is hidden unless enabled.
    experimental_runpod: bool = False

    @classmethod
    def from_env(cls) -> "Config":
        return cls(
            data_dir=Path(os.environ.get("BYOLLM_DATA_DIR", DEFAULT_DATA_DIR)).resolve(),
            host=os.environ.get("BYOLLM_HOST", "127.0.0.1"),
            port=int(os.environ.get("BYOLLM_PORT", "3000")),
            admin_password=os.environ.get("BYOLLM_ADMIN_PASSWORD") or None,
            experimental_runpod=os.environ.get("BYOLLM_EXPERIMENTAL_RUNPOD") == "1",
        )

    def check_exposure(self) -> None:
        """Refuse to listen beyond localhost without a login (SPEC.md §6)."""
        # In Docker the app must bind 0.0.0.0; docker-compose.yml publishes it on 127.0.0.1 only.
        in_container = os.environ.get("BYOLLM_TRUST_CONTAINER") == "1"
        if self.host not in LOCAL_HOSTS and not self.admin_password and not in_container:
            raise SystemExit(
                f"Refusing to listen on {self.host} without BYOLLM_ADMIN_PASSWORD. "
                "Use an SSH tunnel or Tailscale instead, or set a password (see SPEC.md §5)."
            )


SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, path TEXT NOT NULL, size_bytes INTEGER,
    created REAL, report TEXT
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, name TEXT, dataset_id TEXT, spec TEXT NOT NULL, plan TEXT,
    state TEXT NOT NULL, error TEXT, summary TEXT, remote TEXT, created REAL, updated REAL
);
CREATE TABLE IF NOT EXISTS events (
    job_id TEXT NOT NULL, seq INTEGER NOT NULL, body TEXT NOT NULL, PRIMARY KEY (job_id, seq)
);
CREATE TABLE IF NOT EXISTS secrets (name TEXT PRIMARY KEY, value BLOB NOT NULL, updated REAL);
CREATE TABLE IF NOT EXISTS prefs (name TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

SECRET_NAMES = {
    "hf_token": "Hugging Face token",
    "modal_token_id": "Modal token ID",
    "modal_token_secret": "Modal token secret",
    "runpod_api_key": "RunPod API key",
}


class Store:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        (cfg.data_dir / "datasets").mkdir(exist_ok=True)
        (cfg.data_dir / "runs").mkdir(exist_ok=True)
        self._lock = threading.RLock()
        self.db = sqlite3.connect(cfg.data_dir / "byollm.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self._fernet = Fernet(self._load_key())

    # ------------------------------------------------------------------ helpers

    def execute(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self.db.execute(sql, args)
            self.db.commit()
            return cur

    def query(self, sql: str, args: tuple = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    @staticmethod
    def new_id(prefix: str) -> str:
        return f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

    # ------------------------------------------------------------------ secrets

    def _load_key(self) -> bytes:
        if key := os.environ.get("BYOLLM_SECRET_KEY"):
            return key.encode()
        path = self.cfg.data_dir / "secret.key"
        if not path.exists():
            path.write_bytes(Fernet.generate_key())
            try:
                path.chmod(0o600)
            except OSError:
                pass
        return path.read_bytes().strip()

    def set_secret(self, name: str, value: str | None) -> None:
        if name not in SECRET_NAMES:
            raise KeyError(name)
        if not value:
            self.execute("DELETE FROM secrets WHERE name = ?", (name,))
            return
        self.execute(
            "INSERT OR REPLACE INTO secrets (name, value, updated) VALUES (?, ?, ?)",
            (name, self._fernet.encrypt(value.strip().encode()), time.time()),
        )

    def get_secret(self, name: str) -> str | None:
        rows = self.query("SELECT value FROM secrets WHERE name = ?", (name,))
        if not rows:
            return None
        try:
            return self._fernet.decrypt(rows[0]["value"]).decode()
        except InvalidToken:
            return None  # key changed: treat as unset

    def masked_secrets(self) -> dict[str, dict[str, Any]]:
        out = {}
        for name, label in SECRET_NAMES.items():
            v = self.get_secret(name)
            out[name] = {"label": label, "set": v is not None, "hint": f"••••{v[-4:]}" if v else None}
        return out

    def compute_env(self) -> dict[str, str]:
        """Environment for trainer subprocesses: only the credentials they need."""
        env = {}
        if hf := self.get_secret("hf_token"):
            env["HF_TOKEN"] = hf
        tid, tsec = self.get_secret("modal_token_id"), self.get_secret("modal_token_secret")
        if tid and tsec:
            env["MODAL_TOKEN_ID"], env["MODAL_TOKEN_SECRET"] = tid, tsec
        if rp := self.get_secret("runpod_api_key"):
            env["RUNPOD_API_KEY"] = rp
        return env

    # ------------------------------------------------------------------ prefs

    def get_pref(self, name: str, default: Any = None) -> Any:
        rows = self.query("SELECT value FROM prefs WHERE name = ?", (name,))
        return json.loads(rows[0]["value"]) if rows else default

    def set_pref(self, name: str, value: Any) -> None:
        self.execute("INSERT OR REPLACE INTO prefs (name, value) VALUES (?, ?)", (name, json.dumps(value)))
