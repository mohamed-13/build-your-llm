"""Load, detect, validate and normalize text fine-tuning data.

Implements docs/data-formats.md §1. No model or tokenizer is needed here, so this
runs in the app for free before any GPU time is spent.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FORMATS = ("chat", "instruction", "prompt_completion", "text")
OUTPUT_ALIASES = ("output", "response", "answer")
ROLES = ("system", "user", "assistant")
EVAL_SPLIT_NAMES = {"eval", "validation", "valid", "val", "test"}
MIN_ROWS_ERROR = 10
MIN_ROWS_WARN = 100
MAX_LISTED_DROPS = 50

KNOWN_COLUMNS = {
    "chat": {"messages"},
    "instruction": {"instruction", "input", "system", *OUTPUT_ALIASES},
    "prompt_completion": {"prompt", "completion", "system"},
    "text": {"text"},
}
META_COLUMNS = {"split", "id"}


class DataError(Exception):
    """Raised when the dataset cannot be used. Carries the validation report."""

    def __init__(self, message: str, report: "Report | None" = None):
        super().__init__(message)
        self.report = report


@dataclass
class Report:
    format: str | None = None
    total_rows: int = 0
    usable_rows: int = 0
    train_rows: int = 0
    eval_rows: int = 0
    dropped_count: int = 0
    dropped: list[dict[str, Any]] = field(default_factory=list)
    duplicates: int = 0
    unknown_columns: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)
    token_stats: dict[str, Any] | None = None
    task: str = "text_sft"
    vision: dict[str, Any] | None = None  # classes, image stats, unused images (vision tasks)

    def drop(self, row: int, reason: str) -> None:
        self.dropped_count += 1
        if len(self.dropped) < MAX_LISTED_DROPS:
            self.dropped.append({"row": row, "reason": reason})

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        d["ok"] = self.ok
        return d


@dataclass
class Example:
    """A normalized training example: either a chat or raw text."""

    row: int
    messages: list[dict[str, str]] | None = None
    text: str | None = None
    split: str | None = None  # "train" | "eval" | None (decide later)


# --------------------------------------------------------------------------- loading


def load_rows(uri: str) -> list[dict[str, Any]]:
    """Read a dataset into a list of dicts. Raises DataError if the file itself is unreadable."""
    if uri.startswith("hf://"):
        return _load_hf(uri[len("hf://"):])

    path = Path(uri)
    if not path.exists():
        raise DataError(f"Dataset not found: {uri}")
    suffix = path.suffix.lower()
    try:
        if suffix == ".jsonl":
            return _load_jsonl(path)
        if suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(data, list):
                raise DataError("A .json dataset must be a top-level array of objects.")
            return [r if isinstance(r, dict) else {"__invalid__": "row is not a JSON object"} for r in data]
        if suffix == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as f:
                return [dict(r) for r in csv.DictReader(f)]
        if suffix == ".parquet":
            import pyarrow.parquet as pq

            return pq.read_table(path).to_pylist()
    except UnicodeDecodeError as e:
        raise DataError(f"File is not valid UTF-8 text: {e}") from e
    except json.JSONDecodeError as e:
        raise DataError(f"File is not valid JSON: {e}") from e
    except csv.Error as e:
        raise DataError(f"CSV could not be parsed: {e}") from e
    raise DataError(f"Unsupported file type '{suffix}'. Use .jsonl, .json, .csv or .parquet.")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                rows.append({"__invalid__": f"line is not valid JSON ({e.msg})"})
                continue
            rows.append(obj if isinstance(obj, dict) else {"__invalid__": "line is not a JSON object"})
    return rows


def _load_hf(ref: str) -> list[dict[str, Any]]:
    from datasets import load_dataset

    name, _, split = ref.partition(":")
    try:
        ds = load_dataset(name, split=split or "train")
    except Exception as e:  # noqa: BLE001 - surface any hub error to the user
        raise DataError(f"Could not load Hugging Face dataset '{ref}': {e}") from e
    return ds.to_list()


# --------------------------------------------------------------------------- detection


def detect_format(rows: list[dict[str, Any]]) -> str | None:
    keys: set[str] = set()
    for r in rows:
        keys.update(k for k, v in r.items() if not _is_blank(v))
    if "messages" in keys:
        return "chat"
    if "instruction" in keys and keys & set(OUTPUT_ALIASES):
        return "instruction"
    if {"prompt", "completion"} <= keys:
        return "prompt_completion"
    if "text" in keys:
        return "text"
    return None


# --------------------------------------------------------------------------- normalizing


def _is_blank(v: Any) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def _as_text(v: Any, field_name: str) -> str:
    """Coerce scalars to text; reject containers. Raises ValueError with a readable reason."""
    if _is_blank(v):
        raise ValueError(f"'{field_name}' is missing or empty")
    if isinstance(v, bool) or isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, str):
        return v
    raise ValueError(f"'{field_name}' must be text, got {type(v).__name__}")


def _opt_text(v: Any, field_name: str) -> str | None:
    return None if _is_blank(v) else _as_text(v, field_name)


def _parse_messages(raw: Any) -> list[dict[str, str]]:
    if isinstance(raw, str):  # CSV cell holding a JSON array
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ValueError("'messages' is not a valid JSON array") from e
    if not isinstance(raw, list) or not raw:
        raise ValueError("'messages' must be a non-empty list")
    msgs: list[dict[str, str]] = []
    for i, m in enumerate(raw):
        if not isinstance(m, dict):
            raise ValueError(f"message {i} is not an object")
        role = m.get("role")
        if role not in ROLES:
            raise ValueError(f"message {i} has invalid role {role!r} (use system, user or assistant)")
        msgs.append({"role": role, "content": _as_text(m.get("content"), f"messages[{i}].content")})
    roles = [m["role"] for m in msgs]
    if roles.count("system") > 1 or ("system" in roles and roles[0] != "system"):
        raise ValueError("at most one system message is allowed, and it must come first")
    if "user" not in roles:
        raise ValueError("needs at least one user message")
    if roles[-1] != "assistant":
        raise ValueError("the last message must be from the assistant")
    return msgs


def _to_messages(system: str | None, user: str, assistant: str) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": system}] if system else []
    return msgs + [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]


def normalize_row(row: dict[str, Any], fmt: str) -> tuple[list[dict[str, str]] | None, str | None]:
    """Return (messages, text) for one row. Raises ValueError with the drop reason."""
    if "__invalid__" in row:
        raise ValueError(row["__invalid__"])
    if fmt == "chat":
        return _parse_messages(row.get("messages")), None
    if fmt == "instruction":
        instruction = _as_text(row.get("instruction"), "instruction")
        out_key = next((k for k in OUTPUT_ALIASES if not _is_blank(row.get(k))), "output")
        output = _as_text(row.get(out_key), "output")
        extra = _opt_text(row.get("input"), "input")
        user = f"{instruction}\n\n{extra}" if extra else instruction
        return _to_messages(_opt_text(row.get("system"), "system"), user, output), None
    if fmt == "prompt_completion":
        prompt = _as_text(row.get("prompt"), "prompt")
        completion = _as_text(row.get("completion"), "completion")
        return _to_messages(_opt_text(row.get("system"), "system"), prompt, completion), None
    if fmt == "text":
        return None, _as_text(row.get("text"), "text")
    raise ValueError(f"unknown format {fmt}")


def _parse_split(v: Any) -> str | None:
    if _is_blank(v):
        return None
    s = str(v).strip().lower()
    if s == "train":
        return "train"
    if s in EVAL_SPLIT_NAMES:
        return "eval"
    raise ValueError(f"'split' must be 'train' or 'eval', got {v!r}")


# --------------------------------------------------------------------------- main entry


def prepare(
    uri: str,
    fmt: str = "auto",
    column_map: dict[str, str] | None = None,
    system_prompt: str | None = None,
    eval_split: float = 0.1,
    seed: int = 42,
) -> tuple[list[Example], list[Example], Report]:
    """Load + validate + normalize + split. Raises DataError if the data is unusable."""
    report = Report()
    rows = load_rows(uri)
    if column_map:
        rows = [{column_map.get(k, k): v for k, v in r.items()} for r in rows]
    report.total_rows = len(rows)
    if not rows:
        report.errors.append("The dataset is empty.")
        raise DataError("The dataset is empty.", report)

    fmt = detect_format(rows) if fmt == "auto" else fmt
    if fmt is None:
        msg = (
            "Could not recognise the format. Expected a 'messages' column (chat), "
            "'instruction' + 'output' (instruction), 'prompt' + 'completion', or 'text'. "
            "Use column_map to rename your columns."
        )
        report.errors.append(msg)
        raise DataError(msg, report)
    report.format = fmt

    all_keys = {k for r in rows for k in r if k != "__invalid__"}
    unknown = sorted(all_keys - KNOWN_COLUMNS[fmt] - META_COLUMNS)
    report.unknown_columns = unknown
    if unknown:
        report.info.append(f"Ignored columns: {', '.join(unknown)}")

    examples: list[Example] = []
    seen: set[str] = set()
    for i, row in enumerate(rows, start=1):
        try:
            messages, text = normalize_row(row, fmt)
            split = _parse_split(row.get("split"))
        except ValueError as e:
            report.drop(i, str(e))
            continue
        if messages is not None and system_prompt and messages[0]["role"] != "system":
            messages = [{"role": "system", "content": system_prompt}] + messages
        key = hashlib.sha1(json.dumps([messages, text], sort_keys=True).encode()).hexdigest()
        if key in seen:
            report.duplicates += 1
        seen.add(key)
        examples.append(Example(row=i, messages=messages, text=text, split=split))

    report.usable_rows = len(examples)
    if report.dropped_count > report.total_rows / 2:
        report.errors.append(
            f"{report.dropped_count} of {report.total_rows} rows are invalid; the file probably "
            f"mixes formats or uses different column names. First problem: "
            f"row {report.dropped[0]['row']}: {report.dropped[0]['reason']}."
        )
    elif report.dropped_count:
        report.warnings.append(f"{report.dropped_count} invalid rows were dropped (see 'dropped').")
    if report.duplicates:
        report.warnings.append(f"{report.duplicates} exact duplicate rows (kept).")
    if report.usable_rows < MIN_ROWS_ERROR:
        report.errors.append(f"Only {report.usable_rows} usable rows; at least {MIN_ROWS_ERROR} are required.")
    elif report.usable_rows < MIN_ROWS_WARN:
        report.warnings.append(
            f"Only {report.usable_rows} usable rows. Results are usually weak below a few hundred examples."
        )

    train, evals = _split(examples, eval_split, seed)
    report.train_rows, report.eval_rows = len(train), len(evals)
    if evals and len(evals) < 5:
        report.warnings.append(f"The eval split has only {len(evals)} rows; eval metrics will be noisy.")

    if report.errors:
        raise DataError(report.errors[0], report)
    return train, evals, report


def _split(examples: list[Example], eval_split: float, seed: int) -> tuple[list[Example], list[Example]]:
    if any(e.split for e in examples):  # user-provided split wins
        return [e for e in examples if e.split != "eval"], [e for e in examples if e.split == "eval"]
    if eval_split <= 0 or len(examples) < MIN_ROWS_ERROR:
        return list(examples), []
    shuffled = examples[:]
    random.Random(seed).shuffle(shuffled)
    n_eval = max(1, round(len(shuffled) * eval_split))
    return shuffled[n_eval:], shuffled[:n_eval]


def validate_spec_data(spec) -> "Report":
    """Validate a job's dataset (text or images) exactly as training will. Raises DataError."""
    d = spec.dataset
    if spec.task == "text_sft":
        return prepare(d.uri, d.format, d.column_map, d.system_prompt, d.eval_split, spec.train.seed)[2]
    from .vision_data import prepare_images

    return prepare_images(d.uri, spec.task, d.eval_split, spec.train.seed, d.system_prompt)[2]
