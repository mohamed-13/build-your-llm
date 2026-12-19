"""Pre-flight estimator. Uses hand-made model profiles, so no downloads."""

from byollm_trainer.estimate import GPUS, ModelProfile, estimate_memory, plan_job
from byollm_trainer.spec import JobSpec

# Roughly Qwen2.5-0.5B and a ~7B model.
SMALL = ModelProfile("small", 494_000_000, 136_000_000, 358_000_000, 550_000, 896, 24, 151_936)
BIG = ModelProfile("big", 7_600_000_000, 545_000_000, 6_530_000_000, 2_500_000, 3584, 28, 152_064)


def spec(**over):
    base = {"job_id": "j", "base_model": "m", "method": "qlora", "dataset": {"uri": "d", "max_seq_len": 512},
            "train": {"batch_size": 4}, "output": {"uri": "o"}, "compute": {"backend": "modal", "gpu": "T4"}}
    for k, v in over.items():
        base[k] = {**base[k], **v} if isinstance(v, dict) and k in base else v
    return JobSpec.model_validate(base)


STATS = {"p95": 100, "max": 130, "total_tokens": 2200}


def test_matches_measured_t4_run():
    """Measured: Qwen2.5-0.5B QLoRA, batch 4, ~130-token batches on a T4 peaked at 1.96 GB."""
    plan = plan_job(spec(), STATS, prof=SMALL)
    assert plan.verdict == "fits"
    assert 1.5 <= plan.memory["total_gb"] <= 2.6


def test_method_ordering():
    m = {meth: estimate_memory(BIG, meth, 16, 1, 512, True).total_gb for meth in ("full", "lora", "qlora")}
    assert m["full"] > m["lora"] > m["qlora"]


def test_fitting_job_needs_approval_only_for_cost_and_has_no_suggestions():
    plan = plan_job(spec(), STATS, prof=SMALL)
    assert plan.suggestions == []
    assert plan.needs_approval  # a cloud GPU costs money: always confirm


def test_too_big_suggests_combined_savers_on_same_gpu():
    s = spec(method="lora", train={"batch_size": 8, "gradient_checkpointing": False}, dataset={"max_seq_len": 2048})
    plan = plan_job(s, {"p95": 700, "max": 2048, "total_tokens": 10**6}, prof=BIG)
    assert plan.verdict == "no" and plan.needs_approval
    combo = plan.suggestions[0]
    assert combo["kind"] == "settings" and combo["changes"]["method"] == "qlora"
    assert combo["memory_gb"] <= GPUS["T4"]["vram_gb"] * 0.85


def test_suggests_bigger_gpu_when_settings_cannot_save_it():
    s = spec(method="qlora", train={"batch_size": 1, "gradient_checkpointing": True})
    huge = ModelProfile("huge", 70_000_000_000, 1_000_000_000, 68_000_000_000, 8_000_000, 8192, 80, 128_000)
    plan = plan_job(s, STATS, prof=huge)
    kinds = [x["kind"] for x in plan.suggestions]
    assert "gpu" in kinds
    gpu_sug = next(x for x in plan.suggestions if x["kind"] == "gpu")
    assert GPUS[gpu_sug["gpu"]]["vram_gb"] > 16


def test_impossible_model_suggests_smaller_model():
    giant = ModelProfile("giant", 400_000_000_000, 2_000_000_000, 398_000_000_000, 20_000_000, 16384, 126, 128_000)
    plan = plan_job(spec(train={"batch_size": 1}), STATS, prof=giant)
    assert [x["kind"] for x in plan.suggestions] == ["model"]


def test_cpu_local_plan():
    s = spec(method="lora", compute={"backend": "local", "gpu": None})
    plan = plan_job(s, STATS, prof=SMALL)
    assert plan.verdict == "cpu" and not plan.needs_approval  # free local run
    assert plan_job(spec(compute={"backend": "local", "gpu": None}), STATS, prof=SMALL).verdict == "no"  # QLoRA on CPU


def test_qlora_on_cpu_offers_lora_locally_or_a_cloud_gpu():
    plan = plan_job(spec(compute={"backend": "local", "gpu": None}), STATS, prof=SMALL)
    by_kind = {x["kind"]: x for x in plan.suggestions}
    assert by_kind["settings"]["changes"] == {"method": "lora"}
    assert by_kind["gpu"]["changes"]["compute"] == {"backend": "modal", "gpu": "T4"}


def test_runpod_uses_its_own_gpu_catalog_and_longer_startup():
    s = spec(compute={"backend": "runpod", "gpu": "NVIDIA L4"})
    plan = plan_job(s, STATS, prof=SMALL)
    ids = [o["gpu"] for o in plan.options]
    assert "NVIDIA L4" in ids and "T4" not in ids
    assert plan.verdict == "fits" and plan.needs_approval
    l4 = next(o for o in plan.options if o["gpu"] == "NVIDIA L4")
    assert l4["minutes"][0] >= 4  # pod boot + package install
    # live prices from the app override the static table
    live = {"NVIDIA L4": {"vram_gb": 24, "usd_per_hr": 9.99, "tflops": 121, "bf16": True}}
    assert plan_job(s, STATS, prof=SMALL, catalog=live).options[0]["usd_per_hr"] == 9.99


# ViT-Base-like classifier: 86M params, 197 patch tokens per image, no vocabulary.
VIT = ModelProfile("vit", 86_000_000, 600_000, 85_000_000, 165_888, 768, 12, 0, task="image_cls", tokens_per_image=197)


def test_image_classifier_plan_counts_images_and_never_suggests_qlora():
    s = spec(task="image_cls", method="full", train={"batch_size": 512, "gradient_checkpointing": False})
    plan = plan_job(s, {"images": 1000}, prof=VIT)
    assert plan.assumptions["seq_len_used"] == 197
    assert plan.assumptions["train_tokens"] == int(1000 * 0.9 * 197 * 3)
    assert plan.memory["logits_gb"] == 0
    assert plan.verdict == "no"  # 512 images at once is too much for a T4
    titles = " ".join(x["title"] for x in plan.suggestions)
    assert "QLoRA" not in titles and "max_seq_len" not in titles
    assert any("Batch size" in x["title"] or "Combine" in x["title"] or "LoRA" in x["title"] for x in plan.suggestions)


def test_vision_profiles_skip_frozen_parts():
    """Real configs (download config.json only): the VLM's LoRA count excludes the vision tower."""
    from byollm_trainer.estimate import profile_model

    cls = profile_model("facebook/dinov2-small", task="image_cls")
    assert cls.vocab == 0 and cls.tokens_per_image == 257 and 20e6 < cls.total_params < 25e6
    vlm = profile_model("HuggingFaceTB/SmolVLM-256M-Instruct", task="vlm_sft")
    text_only = profile_model("HuggingFaceTB/SmolLM2-135M-Instruct")
    assert vlm.vocab > 40_000 and vlm.total_params > 250e6
    assert vlm.lora_params_per_rank < 2 * text_only.lora_params_per_rank  # language model only, not SigLIP


def test_estimates_match_every_measured_run():
    """All measured GPU runs (T4 + the A10G benchmark) are predicted within 20% (configs only, no weights)."""
    from byollm_trainer.estimate import CALIBRATION, GPUS, estimate_memory, profile_model

    profiles = {}
    for model, method, gpu, batch, seq, ckpt, dropout, measured in CALIBRATION:
        prof = profiles.setdefault(model, profile_model(model))
        est = estimate_memory(prof, method, 16, batch, seq, ckpt, GPUS[gpu]["bf16"], dropout).total_gb
        assert abs(est - measured) / measured < 0.2, (model, method, batch, ckpt, est, measured)
