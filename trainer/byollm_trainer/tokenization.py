"""Turn normalized examples into token ids + loss labels (docs/data-formats.md §1.4).

Only assistant replies are learned for chat data: every other token gets label -100.
Assistant spans are found at the *character* level from the rendered chat template,
then mapped to tokens via offset mappings, which keeps it robust to tokenizer merges.
"""

from __future__ import annotations

import statistics
from typing import Any

from .data import Example, Report

IGNORE = -100

FALLBACK_HEADERS = {"system": "### System:\n", "user": "### User:\n", "assistant": "### Assistant:\n"}


class TemplateError(ValueError):
    pass


class ChatRenderer:
    """Renders chats with the model's own template, or a simple fallback for base models."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.has_template = bool(getattr(tokenizer, "chat_template", None))
        self.fold_system = False  # set if the template rejects a system role (e.g. Gemma)

    def _prep(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        if self.fold_system and messages and messages[0]["role"] == "system":
            sys_msg, rest = messages[0]["content"], messages[1:]
            if rest and rest[0]["role"] == "user":
                rest = [{"role": "user", "content": f"{sys_msg}\n\n{rest[0]['content']}"}] + rest[1:]
            return rest
        return messages

    def render(self, messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
        if not self.has_template:
            out = "".join(
                FALLBACK_HEADERS[m["role"]] + m["content"]
                + (self.tok.eos_token or "" if m["role"] == "assistant" else "") + "\n\n"
                for m in messages
            )
            return out + (FALLBACK_HEADERS["assistant"] if add_generation_prompt else "")
        try:
            return self.tok.apply_chat_template(
                self._prep(messages), tokenize=False, add_generation_prompt=add_generation_prompt
            )
        except Exception:
            if self.fold_system or not any(m["role"] == "system" for m in messages):
                raise
            self.fold_system = True
            return self.render(messages, add_generation_prompt)

    def assistant_spans(self, messages: list[dict[str, str]]) -> tuple[str, list[tuple[int, int]]]:
        """Full rendered text + (start, end) char spans of every assistant reply."""
        full = self.render(messages, add_generation_prompt=False)
        spans: list[tuple[int, int]] = []
        for i, m in enumerate(messages):
            if m["role"] != "assistant":
                continue
            prefix = self.render(messages[:i], add_generation_prompt=True)
            upto = self.render(messages[: i + 1], add_generation_prompt=False)
            if full.startswith(upto) and upto.startswith(prefix):
                spans.append((len(prefix), len(upto)))
        if not spans:
            # Template is not prefix-consistent (e.g. it rewrites earlier turns): learn the last reply only.
            prefix = self.render(messages[:-1], add_generation_prompt=True)
            if not full.startswith(prefix):
                raise TemplateError("could not locate the assistant reply in the model's chat template")
            spans = [(len(prefix), len(full))]
        return full, spans


def _labels_from_spans(offsets, ids: list[int], spans: list[tuple[int, int]]) -> list[int]:
    labels = []
    for tok_id, (start, end) in zip(ids, offsets):
        inside = end > start and any(s <= start < e for s, e in spans)
        labels.append(tok_id if inside else IGNORE)
    return labels


def encode_example(ex: Example, tokenizer, renderer: ChatRenderer, max_len: int) -> tuple[dict[str, list[int]], int, bool]:
    """Returns (features, untruncated_length, was_truncated). Raises ValueError to drop the row."""
    if ex.text is not None:  # raw text: learn every token, end with EOS
        ids = tokenizer(ex.text, add_special_tokens=True)["input_ids"]
        if tokenizer.eos_token_id is not None:
            ids = ids + [tokenizer.eos_token_id]
        labels = list(ids)
    else:
        text, spans = renderer.assistant_spans(ex.messages)
        enc = tokenizer(
            text,
            add_special_tokens=not renderer.has_template,  # templates already include BOS etc.
            return_offsets_mapping=True,
        )
        ids = enc["input_ids"]
        labels = _labels_from_spans(enc["offset_mapping"], ids, spans)

    full_len = len(ids)
    truncated = full_len > max_len
    ids, labels = ids[:max_len], labels[:max_len]
    if all(lbl == IGNORE for lbl in labels):
        raise ValueError(f"the answer is cut off entirely by max_seq_len={max_len}")
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}, full_len, truncated


def encode_all(
    examples: list[Example], tokenizer, max_len: int, report: Report
) -> list[dict[str, list[int]]]:
    renderer = ChatRenderer(tokenizer)
    out, lengths, n_trunc = [], [], 0
    for ex in examples:
        try:
            feats, full_len, truncated = encode_example(ex, tokenizer, renderer, max_len)
        except ValueError as e:
            report.drop(ex.row, str(e))
            continue
        out.append(feats)
        lengths.append(full_len)
        n_trunc += truncated
    if n_trunc:
        report.warnings.append(f"{n_trunc} rows are longer than max_seq_len={max_len} and were truncated.")
    if lengths:
        stats = report.token_stats or {"count": 0, "lengths": []}
        stats["lengths"] = stats.get("lengths", []) + lengths
        report.token_stats = stats
    return out


def summarize_token_stats(report: Report) -> None:
    if not report.token_stats:
        return
    lengths = sorted(report.token_stats.pop("lengths", []))
    if not lengths:
        return
    p95 = lengths[min(len(lengths) - 1, int(0.95 * len(lengths)))]
    report.token_stats = {
        "count": len(lengths),
        "min": lengths[0],
        "median": int(statistics.median(lengths)),
        "p95": p95,
        "max": lengths[-1],
        "total_tokens": sum(lengths),
    }


class PadCollator:
    """Pads a batch to its longest sequence; padded labels are ignored by the loss."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        width = max(len(b["input_ids"]) for b in batch)

        def pad(key: str, value: int):
            return torch.tensor([b[key] + [value] * (width - len(b[key])) for b in batch], dtype=torch.long)

        return {
            "input_ids": pad("input_ids", self.pad_id),
            "attention_mask": pad("attention_mask", 0),
            "labels": pad("labels", IGNORE),
        }
