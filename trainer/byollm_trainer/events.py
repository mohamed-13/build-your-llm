"""Event stream from trainer to app (see SPEC.md §3.4).

Events are plain dicts with a ``type`` and ``ts``. A sink decides where they go:
stdout as JSON Lines (local / agent), a file, or a Modal Queue (cloud).
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any, Callable, Protocol

STATES = (
    "queued", "staging", "provisioning", "loading_model", "training",
    "evaluating", "saving", "succeeded", "failed", "cancelled",
)


class Sink(Protocol):
    def __call__(self, event: dict[str, Any]) -> None: ...


class JsonlSink:
    """Writes one JSON object per line. Stdout carries ONLY events; library logs go to stderr."""

    def __init__(self, stream=None):
        self.stream = stream or sys.stdout

    def __call__(self, event: dict[str, Any]) -> None:
        self.stream.write(json.dumps(event, default=str) + "\n")
        self.stream.flush()


class ListSink:
    """Collects events in memory (tests)."""

    def __init__(self):
        self.events: list[dict[str, Any]] = []

    def __call__(self, event: dict[str, Any]) -> None:
        self.events.append(event)


class FanoutSink:
    def __init__(self, *sinks: Callable[[dict[str, Any]], None]):
        self.sinks = sinks

    def __call__(self, event: dict[str, Any]) -> None:
        for s in self.sinks:
            s(event)


class Emitter:
    def __init__(self, sink: Sink):
        self.sink = sink

    def _emit(self, type_: str, **fields: Any) -> None:
        self.sink(finite({"type": type_, "ts": round(time.time(), 3), **fields}))

    def status(self, state: str, **extra: Any) -> None:
        assert state in STATES, state
        self._emit("status", state=state, **extra)

    def metric(self, **fields: Any) -> None:
        self._emit("metric", **fields)

    def eval(self, **fields: Any) -> None:
        self._emit("eval", **fields)

    def log(self, msg: str, level: str = "info") -> None:
        self._emit("log", level=level, msg=msg)

    def artifact(self, kind: str, uri: str) -> None:
        self._emit("artifact", kind=kind, uri=uri)

    def remote(self, backend: str, **ids: Any) -> None:
        """Identifies the remote job so the app can cancel it even if this process dies."""
        self._emit("remote", backend=backend, **ids)

    def report(self, name: str, data: dict[str, Any]) -> None:
        self._emit("report", name=name, data=data)


def finite(value: Any) -> Any:
    """NaN / inf become None: they are not valid JSON (browsers reject them). Happens e.g. for
    grad_norm on the first fp16 steps, which the gradient scaler skips."""
    import math

    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    return value
