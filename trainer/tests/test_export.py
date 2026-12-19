"""Export: merged model equals base+adapter, model card content, and Hub push (mocked: no network)."""

import pytest

from byollm_trainer.export import REPO_RE, model_card, push_folder

SPEC = {"base_model": "HuggingFaceTB/SmolLM2-135M-Instruct", "method": "lora",
        "lora": {"r": 8, "alpha": 16}, "train": {"epochs": 3, "lr": 2e-4}}
SUMMARY = {"eval_loss": 0.6586, "eval_perplexity": 1.932, "train_loss": 1.0, "steps": 18, "device": "cpu",
           "precision": "fp32", "train_runtime_s": 46.7}
REPORT = {"train_rows": 24, "eval_rows": 6, "format": "chat"}


def test_model_card_has_metadata_metrics_and_usage():
    card = model_card(SPEC, SUMMARY, REPORT, "adapter")
    assert card.startswith("---\nbase_model: HuggingFaceTB/SmolLM2-135M-Instruct\nlibrary_name: peft\n")
    assert "0.6586" in card and "24 train / 6 eval" in card and "AutoPeftModelForCausalLM" in card
    merged = model_card(SPEC, SUMMARY, REPORT, "merged")
    assert "library_name" not in merged and "AutoModelForCausalLM" in merged


@pytest.mark.parametrize("repo,ok", [("alice/my-model", True), ("alice/my.model_2", True),
                                     ("my-model", False), ("alice/../x", False), ("a/b/c", False)])
def test_repo_id_validation(repo, ok):
    assert bool(REPO_RE.match(repo)) is ok


def test_push_is_private_by_default_and_skips_checkpoints(tmp_path, monkeypatch):
    calls = {}

    class FakeApi:
        def __init__(self, token):
            calls["token"] = token

        def create_repo(self, repo_id, private, exist_ok):
            calls["create"] = (repo_id, private, exist_ok)
            return f"https://huggingface.co/{repo_id}"

        def upload_folder(self, **kw):
            calls["upload"] = kw

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    (tmp_path / "adapter_model.safetensors").write_bytes(b"x")
    url = push_folder(tmp_path, "alice/demo", "hf_x", model_card(SPEC, SUMMARY, REPORT, "adapter"))
    assert url == "https://huggingface.co/alice/demo"
    assert calls["create"] == ("alice/demo", True, True)
    assert "checkpoints/*" in calls["upload"]["ignore_patterns"]
    assert 'from_pretrained("alice/demo")' in (tmp_path / "README.md").read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        push_folder(tmp_path, "not-a-repo", "hf_x", "card")


@pytest.mark.slow
def test_merged_model_matches_base_plus_adapter(tmp_path):
    """Merging must not change the model's outputs."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from byollm_trainer.export import merge_adapter

    model_id = SPEC["base_model"]
    torch.manual_seed(0)  # the random (non-zero) LoRA init below must be the same on every run
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    peft = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules="all-linear", init_lora_weights=False))
    peft.save_pretrained(tmp_path / "adapter")
    AutoTokenizer.from_pretrained(model_id).save_pretrained(tmp_path / "adapter")

    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    with torch.no_grad():
        ref = peft(ids).logits

    # fp32 merge reproduces base + adapter to float precision (summation order differs by CPU: ~1e-3).
    out32 = merge_adapter(model_id, tmp_path / "adapter", tmp_path / "merged32", dtype="fp32")
    with torch.no_grad():
        got32 = AutoModelForCausalLM.from_pretrained(out32, dtype=torch.float32)(ids).logits
    assert ((ref - got32).abs().max() / ref.abs().max()).item() < 5e-3  # relative: logits are ~20 in size
    assert torch.equal(ref.argmax(-1), got32.argmax(-1))

    # Default 16-bit export: tiny rounding, same predictions.
    out = merge_adapter(model_id, tmp_path / "adapter", tmp_path / "merged")
    assert (out / "model.safetensors").exists() and (out / "tokenizer_config.json").exists()
    with torch.no_grad():
        got16 = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32)(ids).logits
    assert (ref.argmax(-1) == got16.argmax(-1)).float().mean().item() >= 0.85
