"""Dataset loading, detection and validation (docs/data-formats.md §1). No model needed."""

import csv
import json
from pathlib import Path

import pytest

from byollm_trainer.data import DataError, detect_format, prepare

EXAMPLES = Path(__file__).parent.parent / "examples"


def write_jsonl(path: Path, rows) -> str:
    path.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return str(path)


def chat(q="q", a="a", system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": q}, {"role": "assistant", "content": a}]
    return {"messages": msgs}


# ---------------------------------------------------------------- examples shipped in the repo

@pytest.mark.parametrize("name,fmt,n", [
    ("nl2mongo_chat.jsonl", "chat", 30),
    ("nl2mongo_prompt_completion.jsonl", "prompt_completion", 30),
    ("sentiment_instruction.csv", "instruction", 12),
])
def test_examples_are_valid(name, fmt, n):
    train, evals, report = prepare(str(EXAMPLES / name))
    assert report.ok and report.format == fmt
    assert report.usable_rows == n and len(train) + len(evals) == n
    assert all(e.messages[-1]["role"] == "assistant" for e in train)


# ---------------------------------------------------------------- detection

@pytest.mark.parametrize("row,fmt", [
    (chat(), "chat"),
    ({"instruction": "i", "output": "o"}, "instruction"),
    ({"instruction": "i", "response": "o"}, "instruction"),
    ({"instruction": "i", "answer": "o"}, "instruction"),
    ({"prompt": "p", "completion": "c"}, "prompt_completion"),
    ({"text": "t"}, "text"),
    ({"question": "q", "reply": "r"}, None),
])
def test_detect_format(row, fmt):
    assert detect_format([row]) == fmt


# ---------------------------------------------------------------- normalization

def test_instruction_input_is_joined_and_system_kept(tmp_path):
    rows = [{"instruction": f"Do {i}", "input": "ctx", "output": "out", "system": "sys"} for i in range(12)]
    train, evals, _ = prepare(write_jsonl(tmp_path / "d.jsonl", rows), eval_split=0)
    assert train[0].messages == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Do 0\n\nctx"},
        {"role": "assistant", "content": "out"},
    ]


def test_global_system_prompt_only_added_when_missing(tmp_path):
    rows = [chat(f"q{i}", "a") for i in range(11)] + [chat("own", "a", system="mine")]
    train, _, _ = prepare(write_jsonl(tmp_path / "d.jsonl", rows), system_prompt="GLOBAL", eval_split=0)
    by_q = {e.messages[-2]["content"]: e.messages for e in train}
    assert by_q["q0"][0] == {"role": "system", "content": "GLOBAL"}
    assert by_q["own"][0] == {"role": "system", "content": "mine"}


def test_column_map_and_numeric_labels(tmp_path):
    rows = [{"question": f"q{i}", "label": i % 2} for i in range(12)]
    train, _, report = prepare(write_jsonl(tmp_path / "d.jsonl", rows),
                               column_map={"question": "prompt", "label": "completion"}, eval_split=0)
    assert report.format == "prompt_completion"
    assert train[1].messages[-1]["content"] == "1"


def test_csv_messages_cell_holds_json(tmp_path):
    path = tmp_path / "d.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["messages", "notes"])
        for i in range(12):
            w.writerow([json.dumps(chat(f"q{i}", "a")["messages"]), "x"])
    train, _, report = prepare(str(path), eval_split=0)
    assert report.format == "chat" and len(train) == 12
    assert report.unknown_columns == ["notes"]


# ---------------------------------------------------------------- dropping bad rows

def test_bad_rows_are_dropped_with_reasons(tmp_path):
    good = [chat(f"q{i}", "a") for i in range(12)]
    bad = [
        '{"messages": not json',                                                    # invalid JSON line
        {"messages": [{"role": "user", "content": "q"}]},                           # no assistant
        {"messages": [{"role": "user", "content": "q"}, {"role": "bot", "content": "a"}]},  # bad role
        {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "  "}]},  # empty
        {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"},
                      {"role": "system", "content": "late"}]},                      # system not first
    ]
    _, _, report = prepare(write_jsonl(tmp_path / "d.jsonl", good + bad), eval_split=0)
    assert report.usable_rows == 12 and report.dropped_count == 5
    reasons = " | ".join(d["reason"] for d in report.dropped)
    for fragment in ("not valid JSON", "last message must be from the assistant", "invalid role",
                     "missing or empty", "system message"):
        assert fragment in reasons
    assert [d["row"] for d in report.dropped] == [13, 14, 15, 16, 17]


def test_duplicates_are_counted_but_kept(tmp_path):
    rows = [chat("same", "a")] * 3 + [chat(f"q{i}", "a") for i in range(10)]
    train, _, report = prepare(write_jsonl(tmp_path / "d.jsonl", rows), eval_split=0)
    assert report.duplicates == 2 and len(train) == 13


# ---------------------------------------------------------------- fatal errors

def test_too_few_rows_is_an_error(tmp_path):
    with pytest.raises(DataError, match="at least 10"):
        prepare(write_jsonl(tmp_path / "d.jsonl", [chat()] * 5))


def test_unrecognised_columns_is_an_error(tmp_path):
    with pytest.raises(DataError, match="Could not recognise"):
        prepare(write_jsonl(tmp_path / "d.jsonl", [{"q": "x", "a": "y"}] * 20))


def test_mostly_invalid_rows_is_an_error(tmp_path):
    rows = [chat(f"q{i}", "a") for i in range(12)] + [{"messages": "nope"}] * 20
    with pytest.raises(DataError, match="mixes formats"):
        prepare(write_jsonl(tmp_path / "d.jsonl", rows))


def test_unsupported_extension(tmp_path):
    p = tmp_path / "d.txt"
    p.write_text("hello", encoding="utf-8")
    with pytest.raises(DataError, match="Unsupported file type"):
        prepare(str(p))


def test_json_must_be_array(tmp_path):
    p = tmp_path / "d.json"
    p.write_text('{"messages": []}', encoding="utf-8")
    with pytest.raises(DataError, match="top-level array"):
        prepare(str(p))


# ---------------------------------------------------------------- splits

def test_split_column_wins_over_eval_fraction(tmp_path):
    rows = [{**chat(f"q{i}", "a"), "split": "validation" if i < 3 else "train"} for i in range(12)]
    train, evals, report = prepare(write_jsonl(tmp_path / "d.jsonl", rows), eval_split=0.4)
    assert (len(train), len(evals)) == (9, 3)
    assert any("only 3 rows" in w for w in report.warnings)


def test_random_split_is_deterministic(tmp_path):
    path = write_jsonl(tmp_path / "d.jsonl", [chat(f"q{i}", "a") for i in range(40)])
    a = [e.row for e in prepare(path, eval_split=0.25, seed=1)[1]]
    b = [e.row for e in prepare(path, eval_split=0.25, seed=1)[1]]
    assert a == b and len(a) == 10


def test_events_never_carry_nan():
    """grad_norm can be NaN on skipped fp16 steps; NaN is not valid JSON in the browser."""
    import json

    from byollm_trainer.events import Emitter, ListSink

    sink = ListSink()
    Emitter(sink).metric(step=1, loss=float("nan"), grad_norm=float("inf"), extra={"x": [float("-inf"), 1.0]})
    e = sink.events[0]
    assert e["loss"] is None and e["grad_norm"] is None and e["extra"]["x"] == [None, 1.0]
    json.dumps(e, allow_nan=False)
