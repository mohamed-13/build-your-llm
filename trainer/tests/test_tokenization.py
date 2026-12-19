"""Loss masking: only assistant replies may carry labels. Downloads a tokenizer (~2 MB)."""

import pytest

from byollm_trainer.data import Example, Report
from byollm_trainer.tokenization import IGNORE, ChatRenderer, encode_all, encode_example

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    t = AutoTokenizer.from_pretrained(MODEL)
    t.pad_token = t.pad_token or t.eos_token
    return t


def learned_text(tok, feats) -> str:
    return tok.decode([i for i, l in zip(feats["input_ids"], feats["labels"]) if l != IGNORE])


MULTI = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "FIRST_REPLY"},
    {"role": "user", "content": "And?"},
    {"role": "assistant", "content": "SECOND_REPLY"},
]


def test_only_assistant_turns_are_learned(tok):
    feats, _, truncated = encode_example(Example(row=1, messages=MULTI), tok, ChatRenderer(tok), 512)
    learned = learned_text(tok, feats)
    assert "FIRST_REPLY" in learned and "SECOND_REPLY" in learned
    for leaked in ("Be brief", "Hi", "And?", "user", "system"):
        assert leaked not in learned
    assert not truncated
    assert len(feats["input_ids"]) == len(feats["labels"]) == len(feats["attention_mask"])


def test_end_of_turn_token_is_learned(tok):
    """The model must learn to stop: the template's end-of-turn token is inside the label span."""
    feats, _, _ = encode_example(Example(row=1, messages=MULTI[:3]), tok, ChatRenderer(tok), 512)
    assert "<|im_end|>" in learned_text(tok, feats)


def test_fallback_template_for_base_models(tok):
    renderer = ChatRenderer(tok)
    renderer.has_template = False
    feats, _, _ = encode_example(Example(row=1, messages=MULTI[:3]), tok, renderer, 512)
    learned = learned_text(tok, feats)
    assert "FIRST_REPLY" in learned and "### User" not in learned and "Hi" not in learned


def test_raw_text_learns_every_token(tok):
    feats, _, _ = encode_example(Example(row=1, text="plain domain text"), tok, ChatRenderer(tok), 512)
    assert feats["labels"] == feats["input_ids"]
    assert feats["input_ids"][-1] == tok.eos_token_id


def test_truncation_and_drop_when_answer_cut_off(tok):
    long_q = [{"role": "user", "content": "word " * 400}, {"role": "assistant", "content": "ANSWER"}]
    long_a = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "word " * 400}]
    report = Report()
    out = encode_all([Example(row=7, messages=long_q), Example(row=8, messages=long_a)], tok, 64, report)
    assert len(out) == 1 and len(out[0]["input_ids"]) == 64  # long answer kept, cut to 64 tokens
    assert report.dropped == [{"row": 7, "reason": "the answer is cut off entirely by max_seq_len=64"}]
    assert any("1 rows are longer" in w for w in report.warnings)
