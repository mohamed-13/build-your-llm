"""Load and validate image datasets (docs/data-formats.md §2 and §3).

Accepts a .zip (extracted safely next to it) or an already-extracted folder.

  image_cls  one folder per class            cats/a.jpg, dogs/b.png
             or labels.csv                   path,label[,split]
  vlm_sft    data.jsonl / data.csv + images  {"image", "prompt", "response"} or {"image", "messages"}
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .data import MIN_ROWS_ERROR, MIN_ROWS_WARN, DataError, Report, _parse_messages, _parse_split, _as_text

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_UNZIPPED_BYTES = 8 * 1024**3
MAX_FILES = 200_000
MIN_PER_CLASS = 5
WARN_PER_CLASS = 20
IGNORED_DIRS = {"__MACOSX", ".git"}


@dataclass
class ImageExample:
    row: int
    image: Path
    label: str | None = None                       # image_cls
    messages: list[dict[str, str]] | None = None   # vlm_sft (image attached to the first user turn)
    split: str | None = None


# --------------------------------------------------------------------------- unpacking


def open_dataset_root(uri: str | Path) -> Path:
    """Folder to read from. A .zip is extracted (once) to '<name>.extracted/' beside it."""
    path = Path(uri)
    if not path.exists():
        raise DataError(f"Dataset not found: {uri}")
    if path.is_dir():
        root = path
    elif path.suffix.lower() == ".zip":
        root = path.with_name(path.name + ".extracted")
        if not root.exists():
            _safe_extract(path, root)
    else:
        raise DataError("Image datasets must be a .zip file (or a folder).")
    # A zip often wraps everything in one top-level folder: step into it.
    entries = [p for p in root.iterdir() if p.name not in IGNORED_DIRS and not p.name.startswith(".")]
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return root


def _safe_extract(zip_path: Path, dest: Path) -> None:
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        with zipfile.ZipFile(zip_path) as z:
            infos = z.infolist()
            if len(infos) > MAX_FILES:
                raise DataError(f"The zip has {len(infos)} files; the limit is {MAX_FILES}.")
            if sum(i.file_size for i in infos) > MAX_UNZIPPED_BYTES:
                raise DataError("The zip expands to more than 8 GB.")
            if any(i.flag_bits & 0x1 for i in infos):
                raise DataError("Encrypted (password-protected) zips are not supported.")
            base = tmp.resolve()
            for info in infos:
                target = (tmp / info.filename).resolve()
                if base not in target.parents and target != base:
                    raise DataError(f"Unsafe path in zip: {info.filename}")  # zip-slip
                is_link = (info.external_attr >> 16) & 0o170000 == 0o120000
                if is_link:
                    continue
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, target.open("wb") as out:
                    shutil.copyfileobj(src, out)
        tmp.rename(dest)
    except zipfile.BadZipFile as e:
        raise DataError(f"Not a valid zip file: {e}") from e
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def detect_task(root: Path) -> str | None:
    if any((root / n).exists() for n in ("data.jsonl", "data.csv")):
        return "vlm_sft"
    if (root / "labels.csv").exists():
        return "image_cls"
    class_dirs = [d for d in root.iterdir() if d.is_dir() and d.name not in IGNORED_DIRS and not d.name.startswith(".")]
    if len(class_dirs) >= 1 and any(_images_in(d) for d in class_dirs):
        return "image_cls"
    return None


def _images_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXT
                  and not any(part in IGNORED_DIRS or part.startswith(".") for part in p.parts))


# --------------------------------------------------------------------------- image checks


def check_image(path: Path) -> tuple[str | None, tuple[int, int] | None]:
    """Returns (problem, (width, height)). Opening + verify catches truncated/corrupt files."""
    from PIL import Image

    if path.suffix.lower() not in IMAGE_EXT:
        return f"unsupported image type '{path.suffix}'", None
    try:
        if path.stat().st_size > MAX_IMAGE_BYTES:
            return "image is larger than 10 MB", None
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            return None, im.size
    except FileNotFoundError:
        return "image file not found", None
    except Exception as e:  # noqa: BLE001 - PIL raises many types
        return f"unreadable image ({type(e).__name__})", None


def _sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def _inside(root: Path, rel: str) -> Path:
    p = (root / rel).resolve()
    if root.resolve() not in p.parents:
        raise ValueError(f"image path '{rel}' points outside the dataset")
    return p


# --------------------------------------------------------------------------- main entry


def prepare_images(uri: str, task: str | None = None, eval_split: float = 0.1, seed: int = 42,
                   system_prompt: str | None = None) -> tuple[list[ImageExample], list[ImageExample], Report]:
    root = open_dataset_root(uri)
    detected = detect_task(root)
    task = task or detected
    report = Report(task=task or "unknown")
    if task is None:
        msg = ("Could not recognise the image dataset. Expected one folder per class (image classification), "
               "a labels.csv (path,label), or a data.jsonl / data.csv with an 'image' column (vision-language).")
        report.errors.append(msg)
        raise DataError(msg, report)
    report.format = {"image_cls": "class folders" if not (root / "labels.csv").exists() else "labels.csv",
                     "vlm_sft": "data.jsonl" if (root / "data.jsonl").exists() else "data.csv"}.get(task, task)
    if task == "image_cls":
        examples = _load_classification(root, report)
    elif task == "vlm_sft":
        examples = _load_vlm(root, report, system_prompt)
    else:
        raise DataError(f"Unknown image task '{task}'", report)

    _image_checks(examples, report)
    report.usable_rows = len(examples)
    if task == "image_cls":
        _class_checks(examples, report)
    elif report.usable_rows < MIN_ROWS_ERROR:
        report.errors.append(f"Only {report.usable_rows} usable rows; at least {MIN_ROWS_ERROR} are required.")
    elif report.usable_rows < MIN_ROWS_WARN:
        report.warnings.append(f"Only {report.usable_rows} usable rows. Vision-language fine-tunes usually need "
                               "a few hundred examples.")
    if report.dropped_count:
        report.warnings.append(f"{report.dropped_count} invalid rows were dropped (see 'dropped').")

    train, evals = _split(examples, eval_split, seed, stratify=task == "image_cls")
    report.train_rows, report.eval_rows = len(train), len(evals)
    _leak_check(train, evals, report)
    if evals and len(evals) < 5:
        report.warnings.append(f"The eval split has only {len(evals)} rows; eval metrics will be noisy.")
    if report.errors:
        raise DataError(report.errors[0], report)
    return train, evals, report


def _load_classification(root: Path, report: Report) -> list[ImageExample]:
    out: list[ImageExample] = []
    labels_csv = root / "labels.csv"
    if labels_csv.exists():
        with labels_csv.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        report.total_rows = len(rows)
        for i, r in enumerate(rows, start=1):
            try:
                path = _inside(root, _as_text(r.get("path"), "path"))
                label = _as_text(r.get("label"), "label").strip()
                out.append(ImageExample(i, path, label=label, split=_parse_split(r.get("split"))))
            except ValueError as e:
                report.drop(i, str(e))
    else:
        i = 0
        for d in sorted(p for p in root.iterdir() if p.is_dir() and p.name not in IGNORED_DIRS
                        and not p.name.startswith(".")):
            for img in _images_in(d):
                i += 1
                out.append(ImageExample(i, img, label=d.name))
        report.total_rows = i
        stray = [p.name for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXT]
        if stray:
            report.info.append(f"{len(stray)} images at the top level were ignored (put them in a class folder).")
    return out


def _load_vlm(root: Path, report: Report, system_prompt: str | None) -> list[ImageExample]:
    from .data import load_rows

    data_file = root / "data.jsonl" if (root / "data.jsonl").exists() else root / "data.csv"
    rows = load_rows(str(data_file))
    report.total_rows = len(rows)
    out: list[ImageExample] = []
    used: set[Path] = set()
    for i, r in enumerate(rows, start=1):
        try:
            if "__invalid__" in r:
                raise ValueError(r["__invalid__"])
            path = _inside(root, _as_text(r.get("image"), "image"))
            if r.get("messages") not in (None, ""):
                msgs = _parse_messages(r["messages"])
            else:
                prompt = _as_text(r.get("prompt") or r.get("question"), "prompt")
                response = _as_text(r.get("response") or r.get("answer"), "response")
                msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]
            if system_prompt and msgs[0]["role"] != "system":
                msgs = [{"role": "system", "content": system_prompt}] + msgs
            out.append(ImageExample(i, path, messages=msgs, split=_parse_split(r.get("split"))))
            used.add(path)
        except ValueError as e:
            report.drop(i, str(e))
    all_images = {p.resolve() for p in _images_in(root)}
    unused = len(all_images - used)
    if unused:
        report.info.append(f"{unused} images in the zip are not referenced by any row.")
    report.vision = {"unused_images": unused}
    return out


def _image_checks(examples: list[ImageExample], report: Report) -> None:
    kept, sizes, seen, dups = [], [], {}, 0
    for ex in examples:
        problem, size = check_image(ex.image)
        if problem:
            report.drop(ex.row, f"{ex.image.name}: {problem}")
            continue
        h = _sha1(ex.image)
        if h in seen:
            dups += 1
        seen[h] = ex.row
        sizes.append(size)
        kept.append(ex)
    examples[:] = kept
    report.duplicates = dups
    if dups:
        report.warnings.append(f"{dups} duplicate images (identical files).")
    vision = report.vision or {}
    if sizes:
        ws, hs = sorted(s[0] for s in sizes), sorted(s[1] for s in sizes)
        vision["image_size"] = {"min": [ws[0], hs[0]], "median": [ws[len(ws) // 2], hs[len(hs) // 2]],
                                "max": [ws[-1], hs[-1]]}
        if ws[0] < 32 or hs[0] < 32:
            report.warnings.append("Some images are smaller than 32 px; they will be upscaled and look blurry.")
    report.vision = vision


def _class_checks(examples: list[ImageExample], report: Report) -> None:
    counts = Counter(ex.label for ex in examples)
    report.vision = {**(report.vision or {}), "classes": dict(sorted(counts.items()))}
    if len(counts) < 2:
        report.errors.append(f"Found {len(counts)} class(es); image classification needs at least 2.")
    small = sorted(c for c, n in counts.items() if n < MIN_PER_CLASS)
    if small:
        report.errors.append(f"Classes with fewer than {MIN_PER_CLASS} images: {', '.join(small)}.")
    few = sorted(c for c, n in counts.items() if MIN_PER_CLASS <= n < WARN_PER_CLASS)
    if few:
        report.warnings.append(f"Classes with fewer than {WARN_PER_CLASS} images (results may be weak): "
                               f"{', '.join(few)}.")
    if counts and max(counts.values()) > 5 * max(1, min(counts.values())):
        report.warnings.append("Classes are very unbalanced (largest is over 5x the smallest).")


def _split(examples, eval_split, seed, stratify):
    if any(e.split for e in examples):
        return [e for e in examples if e.split != "eval"], [e for e in examples if e.split == "eval"]
    if eval_split <= 0 or len(examples) < MIN_ROWS_ERROR:
        return list(examples), []
    rng = random.Random(seed)
    if not stratify:
        shuffled = examples[:]
        rng.shuffle(shuffled)
        n = max(1, round(len(shuffled) * eval_split))
        return shuffled[n:], shuffled[:n]
    train, evals = [], []
    by_label: dict[str, list[ImageExample]] = {}
    for ex in examples:
        by_label.setdefault(ex.label, []).append(ex)
    for items in by_label.values():  # every class appears in eval
        items = items[:]
        rng.shuffle(items)
        n = max(1, round(len(items) * eval_split)) if len(items) >= 2 else 0
        evals += items[:n]
        train += items[n:]
    return train, evals


def _leak_check(train, evals, report: Report) -> None:
    if not evals:
        return
    train_hashes = {_sha1(e.image) for e in train}
    leaked = sum(_sha1(e.image) in train_hashes for e in evals)
    if leaked:
        report.warnings.append(f"{leaked} eval images also appear in the training set (data leakage): "
                               "eval scores will look better than they are.")


def label_maps(examples: list[ImageExample]) -> tuple[dict[int, str], dict[str, int]]:
    labels = sorted({e.label for e in examples})
    return dict(enumerate(labels)), {l: i for i, l in enumerate(labels)}


def preview(examples: list[ImageExample], root: Path, n: int = 6) -> list[dict[str, Any]]:
    ordered = sorted(examples, key=lambda e: e.row)
    if any(e.label for e in ordered):  # classification: cycle through classes so every class shows up
        by_label: dict[str, list[ImageExample]] = {}
        for e in ordered:
            by_label.setdefault(e.label, []).append(e)
        queues = list(by_label.values())
        ordered = [q[i] for i in range(max(map(len, queues))) for q in queues if i < len(q)]
    out = []
    for ex in ordered[:n]:
        out.append({"row": ex.row, "image": ex.image.resolve().relative_to(root.resolve()).as_posix(),
                    "label": ex.label, "messages": ex.messages, "split": ex.split})
    return out


def dumps_report(report: Report) -> str:
    return json.dumps(report.to_dict(), default=str)
