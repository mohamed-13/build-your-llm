"""Pre-flight check: will this job fit on this GPU, how long will it take, what will it cost?

Runs before any GPU is rented. The model is built on PyTorch's "meta" device, which
allocates no memory, so parameter counts (and exact LoRA sizes) come from the real
architecture after downloading only its config.json.

Memory model (per training step, bytes):
  weights      params x bytes/param (4-bit for QLoRA linears, 16-bit otherwise)
  trainable    params x 16 (fp32 weight + grad + 2 Adam moments); 12 for 16-bit full FT
  activations  tokens x hidden x layers x k   (k smaller with gradient checkpointing)
  logits       tokens x vocab x 4 x 3         (fp32 logits + softmax + grad)
  overhead     fixed CUDA / allocator slack
Calibrated against measured runs (see CALIBRATION); treat results as +/-25%.
Time is rougher still: it is a FLOPs-based range plus fixed startup cost.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any

from .spec import JobSpec

GB = 1024**3

# Approximate on-demand prices (USD/hour) for Modal. Prices change: the app lets users
# edit them in Settings. tflops = dense fp16/bf16 tensor throughput.
GPUS: dict[str, dict[str, Any]] = {
    "T4":        {"vram_gb": 16, "usd_per_hr": 0.59, "tflops": 65,  "bf16": False},
    "L4":        {"vram_gb": 24, "usd_per_hr": 0.80, "tflops": 121, "bf16": True},
    "A10G":      {"vram_gb": 24, "usd_per_hr": 1.10, "tflops": 70,  "bf16": True},
    "L40S":      {"vram_gb": 48, "usd_per_hr": 1.95, "tflops": 181, "bf16": True},
    "A100-40GB": {"vram_gb": 40, "usd_per_hr": 2.10, "tflops": 312, "bf16": True},
    "A100-80GB": {"vram_gb": 80, "usd_per_hr": 2.50, "tflops": 312, "bf16": True},
    "H100":      {"vram_gb": 80, "usd_per_hr": 3.95, "tflops": 989, "bf16": True},
}

# RunPod GPU type ids (as the API expects them) with approximate Secure Cloud prices. When a RunPod
# key is saved, the app replaces these prices with live ones from GET /v2/catalog/gpus.
RUNPOD_GPUS: dict[str, dict[str, Any]] = {
    "NVIDIA RTX A5000":         {"vram_gb": 24, "usd_per_hr": 0.27, "tflops": 111, "bf16": True},
    "NVIDIA L4":                {"vram_gb": 24, "usd_per_hr": 0.43, "tflops": 121, "bf16": True},
    "NVIDIA GeForce RTX 4090":  {"vram_gb": 24, "usd_per_hr": 0.69, "tflops": 165, "bf16": True},
    "NVIDIA A40":               {"vram_gb": 48, "usd_per_hr": 0.40, "tflops": 150, "bf16": True},
    "NVIDIA L40S":              {"vram_gb": 48, "usd_per_hr": 0.86, "tflops": 362, "bf16": True},
    "NVIDIA A100 80GB PCIe":    {"vram_gb": 80, "usd_per_hr": 1.64, "tflops": 312, "bf16": True},
    "NVIDIA H100 80GB HBM3":    {"vram_gb": 80, "usd_per_hr": 2.99, "tflops": 989, "bf16": True},
}
CATALOGS = {"modal": GPUS, "runpod": RUNPOD_GPUS, "local": GPUS}
STARTUP_BY_BACKEND = {"runpod": (4.0, 10.0)}  # pod boot + installing PyTorch on a fresh pod

OVERHEAD_GB = 0.6          # CUDA context, allocator fragmentation
FIT_RATIO = 0.85           # "fits" if the estimate uses <= 85% of VRAM
TIGHT_RATIO = 0.97         # "tight" between 85% and 97%: may OOM on unusually long batches
STARTUP_MIN = (2.0, 5.0)   # container start + model download (first run is slowest)
MFU = {"full": 0.30, "lora": 0.25, "qlora": 0.12}  # model FLOPs utilisation (QLoRA dequantises)

# Measured runs used to sanity-check the formulas: (model, method, gpu, batch, avg tokens, measured GB)
# Measured peak memory (GB) the activation model below is fitted to:
# (model, method, gpu, batch, tokens per row, gradient checkpointing, LoRA dropout, measured GB)
CALIBRATION = [
    ("Qwen/Qwen2.5-0.5B-Instruct", "qlora", "T4", 4, 70, True, 0.05, 1.96),
    ("Qwen/Qwen2.5-1.5B-Instruct", "full", "A10G", 8, 222, True, 0.05, 15.46),
    ("Qwen/Qwen2.5-1.5B-Instruct", "lora", "A10G", 8, 222, True, 0.05, 6.71),
    ("Qwen/Qwen2.5-1.5B-Instruct", "qlora", "A10G", 8, 222, True, 0.05, 5.73),
    ("Qwen/Qwen2.5-1.5B-Instruct", "full", "A10G", 8, 222, False, 0.05, 17.33),
    ("Qwen/Qwen2.5-1.5B-Instruct", "lora", "A10G", 16, 222, False, 0.05, 22.49),
    ("Qwen/Qwen2.5-1.5B-Instruct", "qlora", "A10G", 8, 222, False, 0.05, 14.76),
]


@dataclass
class ModelProfile:
    model_id: str
    total_params: int
    embedding_params: int
    linear_params: int
    lora_params_per_rank: int  # LoRA params for r=1 over all linear layers (scale by r)
    hidden: int
    layers: int
    vocab: int
    task: str = "text_sft"
    tokens_per_image: int = 0   # image_cls: patch tokens the encoder sees per image
    ffn_ratio: float = 4.0      # feed-forward width / hidden size (Qwen2.5 ~5.8, Llama ~2.7-3.5)


@dataclass
class MemoryBreakdown:
    weights_gb: float
    trainable_gb: float
    activations_gb: float
    logits_gb: float
    overhead_gb: float

    @property
    def total_gb(self) -> float:
        return round(self.weights_gb + self.trainable_gb + self.activations_gb + self.logits_gb + self.overhead_gb, 2)


@dataclass
class GpuOption:
    gpu: str
    vram_gb: int
    fit: str                      # "fits" | "tight" | "no"
    usage_pct: int
    usd_per_hr: float
    minutes: tuple[float, float]  # rough range
    usd: tuple[float, float]


@dataclass
class Suggestion:
    kind: str           # "settings" | "gpu" | "model"
    title: str
    detail: str
    changes: dict[str, Any] = field(default_factory=dict)  # JobSpec patch the UI can apply
    memory_gb: float | None = None
    gpu: str | None = None


@dataclass
class Plan:
    model: dict[str, Any]
    method: str
    gpu: str | None
    memory: dict[str, Any]
    verdict: str                  # "fits" | "tight" | "no" | "cpu"
    message: str
    options: list[dict[str, Any]]
    suggestions: list[dict[str, Any]]
    needs_approval: bool
    assumptions: dict[str, Any]


# --------------------------------------------------------------------------- model profile


@lru_cache(maxsize=64)
def profile_model(model_id: str, trust_remote_code: bool = False, task: str = "text_sft") -> ModelProfile:
    """Builds the model on the meta device (no weights downloaded, no memory used)."""
    import re

    import torch
    from transformers import (AutoConfig, AutoModelForCausalLM, AutoModelForImageClassification,
                              AutoModelForImageTextToText)

    config = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    cls = {"vlm_sft": AutoModelForImageTextToText, "image_cls": AutoModelForImageClassification}.get(
        task, AutoModelForCausalLM)
    if task == "image_cls":
        config.num_labels = max(2, getattr(config, "num_labels", 2))
    with torch.device("meta"):
        model = cls.from_config(config, trust_remote_code=trust_remote_code)

    # Layers LoRA does not touch: the output head, plus the frozen vision tower of a VLM.
    from .vision_train import CLS_HEAD_NAMES, VLM_EXCLUDE

    def skipped(name: str) -> bool:
        if name.endswith("lm_head"):
            return True
        if task == "vlm_sft":
            return re.fullmatch(VLM_EXCLUDE, name) is not None
        if task == "image_cls":
            return name.split(".")[0] in CLS_HEAD_NAMES
        return False

    seen: set[int] = set()
    total = embedding = linear = lora_r1 = 0
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Embedding):
            embedding += module.weight.numel()
        if isinstance(module, torch.nn.Linear) and not skipped(name):
            linear += module.weight.numel()
            lora_r1 += module.in_features + module.out_features
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel()

    text_cfg = getattr(config, "text_config", config)
    hidden = getattr(text_cfg, "hidden_size", 0) or (getattr(text_cfg, "hidden_sizes", None) or [0])[-1]
    layers = getattr(text_cfg, "num_hidden_layers", 0) or sum(getattr(text_cfg, "depths", None) or [0])
    tokens_per_image = 0
    if task == "image_cls":
        patch = getattr(config, "patch_size", 16) or 16
        tokens_per_image = (224 // patch) ** 2 + 1  # processors centre-crop to 224 px
    return ModelProfile(
        model_id=model_id,
        total_params=total,
        embedding_params=embedding,
        linear_params=linear,
        lora_params_per_rank=lora_r1,
        hidden=hidden,
        layers=layers,
        vocab=0 if task == "image_cls" else getattr(text_cfg, "vocab_size", 0),
        ffn_ratio=round((getattr(text_cfg, "intermediate_size", 0) or 4 * hidden) / max(hidden, 1), 3),
        task=task,
        tokens_per_image=tokens_per_image,
    )


# --------------------------------------------------------------------------- memory


def estimate_memory(
    prof: ModelProfile, method: str, lora_r: int, batch: int, seq_len: int, checkpointing: bool, bf16: bool = True,
    lora_dropout: float = 0.05,
) -> MemoryBreakdown:
    other = prof.total_params - prof.linear_params  # embeddings, norms, untied lm_head
    if method == "qlora":
        weights = prof.linear_params * 0.53 + other * 2   # NF4 + double-quant scales; rest 16-bit
    elif method == "lora":
        weights = prof.total_params * 2
    else:  # full: 16-bit weights with bf16, fp32 weights when AMP needs fp16 master copies
        weights = prof.total_params * (2 if bf16 else 4)

    if method == "full":
        # bf16: gradients and both Adam moments stay bf16 (2 + 2 + 2 bytes). fp16 AMP keeps fp32 master
        # weights (counted above), so gradients and moments are fp32 (4 + 4 + 4 bytes).
        trainable = prof.total_params * (6 if bf16 else 12)
    else:
        trainable = prof.lora_params_per_rank * lora_r * 16   # fp32 weight + grad + 2 moments

    tokens = batch * seq_len
    # Bytes saved for backward per token per layer, in units of `hidden` (fitted to CALIBRATION):
    #  - a 16-bit transformer layer keeps ~12 h plus ~3.3 h per unit of feed-forward width;
    #  - LoRA dropout keeps a dropped-out copy (+ mask) of each adapted layer's input
    #    (q, k, v, o, gate, up: 6 h; down: ffn h), which PEFT skips when dropout is 0;
    #  - QLoRA's k-bit preparation runs norms in fp32, so much of that is stored in fp32.
    k_base = 12 + 3.3 * prof.ffn_ratio
    k = k_base
    if method in ("lora", "qlora") and lora_dropout > 0:
        k += 4.9 * (6 + prof.ffn_ratio)
    if method == "qlora":
        k += 1.55 * k_base
    if checkpointing:  # only each layer's input is kept; one layer at a time is recomputed in full
        activations = tokens * prof.hidden * (2 * prof.layers + k)
    else:
        activations = tokens * prof.hidden * prof.layers * k
    logits = tokens * prof.vocab * 4 * 3

    return MemoryBreakdown(
        weights_gb=round(weights / GB, 2),
        trainable_gb=round(trainable / GB, 2),
        activations_gb=round(activations / GB, 2),
        logits_gb=round(logits / GB, 2),
        overhead_gb=OVERHEAD_GB,
    )


def _fit(total_gb: float, vram_gb: float) -> tuple[str, int]:
    pct = int(round(100 * total_gb / vram_gb))
    if total_gb <= vram_gb * FIT_RATIO:
        return "fits", pct
    if total_gb <= vram_gb * TIGHT_RATIO:
        return "tight", pct
    return "no", pct


# --------------------------------------------------------------------------- time & cost


def estimate_minutes(prof: ModelProfile, method: str, train_tokens: int, gpu: str,
                     cat: dict[str, dict[str, Any]] = GPUS, startup: tuple[float, float] = STARTUP_MIN) -> tuple[float, float]:
    flops = 6 * prof.total_params * train_tokens  # forward + backward
    seconds = flops / (cat[gpu]["tflops"] * 1e12 * MFU[method])
    lo = startup[0] + seconds / 60
    hi = startup[1] + 2.5 * seconds / 60      # small batches and padding run slower
    return round(lo, 1), round(hi, 1)


def _usd(minutes: tuple[float, float], gpu: str, cat: dict[str, dict[str, Any]] = GPUS) -> tuple[float, float]:
    rate = cat[gpu]["usd_per_hr"]
    return round(minutes[0] / 60 * rate, 2), round(minutes[1] / 60 * rate, 2)


# --------------------------------------------------------------------------- plan


def plan_job(
    spec: JobSpec,
    token_stats: dict[str, Any] | None = None,
    available_gpus: list[str] | None = None,
    local_vram_gb: float | None = None,
    prof: ModelProfile | None = None,
    catalog: dict[str, dict[str, Any]] | None = None,
) -> Plan:
    """Full pre-flight plan: memory, verdict on the chosen GPU, all GPU options, and suggestions."""
    prof = prof or profile_model(spec.base_model, spec.trust_remote_code, spec.task)
    t = spec.train
    seq = _effective_seq_len(spec, token_stats, prof)
    train_tokens = _train_tokens(spec, token_stats, seq)
    cat = catalog or CATALOGS.get(spec.compute.backend, GPUS)
    startup = STARTUP_BY_BACKEND.get(spec.compute.backend, STARTUP_MIN)
    gpus = [g for g in (available_gpus or list(cat)) if g in cat]

    def mem(method=spec.method, batch=t.batch_size, s=seq, ckpt=t.gradient_checkpointing, gpu=None):
        bf16 = cat[gpu]["bf16"] if gpu else True
        return estimate_memory(prof, method, spec.lora.r, batch, s, ckpt, bf16, spec.lora.dropout)

    options = []
    for g in gpus:
        m = mem(gpu=g)
        fit, pct = _fit(m.total_gb, cat[g]["vram_gb"])
        minutes = estimate_minutes(prof, spec.method, train_tokens, g, cat, startup)
        options.append(GpuOption(g, cat[g]["vram_gb"], fit, pct, cat[g]["usd_per_hr"], minutes, _usd(minutes, g, cat)))

    chosen = spec.compute.gpu
    if spec.compute.backend == "local" and local_vram_gb is None and chosen is None:
        current = mem()
        verdict, message = "cpu", "No GPU selected: this runs on CPU (fine for tiny models, very slow otherwise)."
        if spec.method == "qlora":
            verdict, message = "no", "QLoRA needs an NVIDIA GPU. Choose LoRA for CPU, or a cloud GPU."
        vram = None
    else:
        vram = local_vram_gb if local_vram_gb is not None else cat.get(chosen or "", {}).get("vram_gb")
        if vram is None:
            raise ValueError(f"Unknown GPU '{chosen}'. Known: {', '.join(cat)}")
        current = mem(gpu=chosen if chosen in cat else None)
        verdict, pct = _fit(current.total_gb, vram)
        where = chosen or "your GPU"
        message = {
            "fits": f"Fits on {where}: ~{current.total_gb} GB of {vram} GB ({pct}%).",
            "tight": f"Tight on {where}: ~{current.total_gb} GB of {vram} GB ({pct}%). It may run out of memory on long batches.",
            "no": f"Will not fit on {where}: needs ~{current.total_gb} GB, the GPU has {vram} GB.",
        }[verdict]

    suggestions = _suggest(spec, prof, seq, token_stats, options, verdict, vram, mem)
    chosen_opt = next((o for o in options if o.gpu == chosen), None)
    return Plan(
        model={"id": prof.model_id, "params_b": round(prof.total_params / 1e9, 3),
               "lora_params": prof.lora_params_per_rank * spec.lora.r if spec.method != "full" else None},
        method=spec.method,
        gpu=chosen,
        memory={**asdict(current), "total_gb": current.total_gb},
        verdict=verdict,
        message=message,
        options=[asdict(o) for o in options],
        suggestions=[asdict(s) for s in suggestions],
        # Anything that costs money, or might fail, needs an explicit OK in the UI.
        needs_approval=verdict in ("tight", "no") or (chosen_opt is not None and chosen_opt.usd[1] > 0),
        assumptions={"seq_len_used": seq, "train_tokens": train_tokens, "accuracy": "memory +/-25%, time rough",
                     "prices": "approximate on-demand USD/hr; editable in Settings"},
    )


def _effective_seq_len(spec: JobSpec, token_stats: dict[str, Any] | None, prof: ModelProfile | None = None) -> int:
    """Batches are padded to their longest row, so plan for the p95-to-max length, capped by max_seq_len."""
    if spec.task == "image_cls":
        return prof.tokens_per_image if prof and prof.tokens_per_image else 257
    if token_stats and token_stats.get("max"):
        return min(spec.dataset.max_seq_len, int(token_stats["max"]))
    return spec.dataset.max_seq_len


def _train_tokens(spec: JobSpec, token_stats: dict[str, Any] | None, seq: int) -> int:
    if token_stats and token_stats.get("images") and spec.task == "image_cls":
        per_epoch = int(token_stats["images"] * (1 - spec.dataset.eval_split) * seq)
    elif token_stats and token_stats.get("total_tokens"):
        per_epoch = int(token_stats["total_tokens"] * (1 - spec.dataset.eval_split))
    else:
        per_epoch = 1000 * seq  # unknown dataset size: assume 1,000 rows
    if spec.train.max_steps > 0:
        eff_batch = spec.train.batch_size * spec.train.grad_accum
        return spec.train.max_steps * eff_batch * seq
    return int(per_epoch * spec.train.epochs)


def _suggest(spec, prof, seq, token_stats, options, verdict, vram, mem) -> list[Suggestion]:
    out: list[Suggestion] = []
    if verdict in ("fits", "cpu"):
        return out
    if vram is None and spec.method == "qlora":  # QLoRA requested on a machine without an NVIDIA GPU
        out.append(Suggestion("settings", "Use LoRA on this machine",
                              "Free, on the CPU. Fine for tiny models; slow for anything above ~0.5B.",
                              {"method": "lora"}, mem(method="lora").total_gb))
    t = spec.train
    p95 = int(token_stats["p95"]) if token_stats and token_stats.get("p95") else None

    # 1) Free fixes on the same GPU, cheapest first.
    candidates: list[tuple[str, str, dict[str, Any], MemoryBreakdown]] = []
    if not t.gradient_checkpointing:
        candidates.append(("Turn on gradient checkpointing", "Trades ~20-30% speed for much less activation memory.",
                           {"train": {"gradient_checkpointing": True}}, mem(ckpt=True)))
    if spec.method == "full":
        candidates.append(("Use LoRA instead of full fine-tuning", "Trains ~1-2% of the weights; usually close in quality.",
                           {"method": "lora"}, mem(method="lora")))
    if spec.method in ("full", "lora") and spec.task != "image_cls":
        candidates.append(("Use QLoRA (4-bit base model)", "Cuts weight memory ~4x; somewhat slower per step.",
                           {"method": "qlora"}, mem(method="qlora")))
    if t.batch_size > 1:
        nb = max(1, t.batch_size // 2)
        candidates.append((f"Batch size {t.batch_size} -> {nb}, grad_accum {t.grad_accum} -> {t.grad_accum * 2}",
                           "Same effective batch, half the activation memory.",
                           {"train": {"batch_size": nb, "grad_accum": t.grad_accum * 2}}, mem(batch=nb)))
    if p95 and p95 < seq and spec.task != "image_cls":
        candidates.append((f"max_seq_len {spec.dataset.max_seq_len} -> {p95}",
                           f"95% of your rows are <= {p95} tokens; longer rows get truncated.",
                           {"dataset": {"max_seq_len": p95}}, mem(s=p95)))
    singles = [(ti, de, ch, m) for ti, de, ch, m in candidates if vram and _fit(m.total_gb, vram)[0] == "fits"]
    for title, detail, changes, m in singles:
        out.append(Suggestion("settings", title, f"{detail} Estimated ~{m.total_gb} GB.", changes, m.total_gb))

    # 1b) No single change is enough: combine savers (checkpointing -> QLoRA -> smaller batches -> p95 length).
    combo_found = False
    if vram and not singles:
        combo = _combined_fix(spec, seq, p95, vram, mem)
        if combo:
            changes, m, steps = combo
            combo_found = True
            out.append(Suggestion("settings", "Combine memory savers",
                                  f"{'; '.join(steps)}. Estimated ~{m.total_gb} GB.", changes, m.total_gb))

    # 2) Cheapest GPU where the current settings fit.
    fitting = sorted((o for o in options if o.fit == "fits"), key=lambda o: o.usd_per_hr)
    if fitting and fitting[0].gpu != spec.compute.gpu:
        o = fitting[0]
        out.append(Suggestion(
            "gpu", f"Switch GPU to {o.gpu} ({o.vram_gb} GB)",
            f"Fits with your current settings at ~{o.usage_pct}% of memory. About ${o.usd_per_hr:.2f}/hr; "
            f"estimated ${o.usd[0]}-${o.usd[1]} for this job ({o.minutes[0]}-{o.minutes[1]} min).",
            {"compute": _cloud(spec, o.gpu)}, None, o.gpu))

    # 2b) Nothing fits on this GPU, even with savers: cheapest bigger GPU + savers.
    if vram and not singles and not combo_found and not fitting:
        for o in sorted(options, key=lambda o: o.usd_per_hr):
            if o.vram_gb <= vram:
                continue
            combo = _combined_fix(spec, seq, p95, o.vram_gb, mem)
            if combo:
                changes, m, steps = combo
                out.append(Suggestion(
                    "gpu", f"Switch GPU to {o.gpu} ({o.vram_gb} GB) and use leaner settings",
                    f"{'; '.join(steps)}. Estimated ~{m.total_gb} GB. About ${o.usd_per_hr:.2f}/hr.",
                    {**changes, "compute": _cloud(spec, o.gpu)}, m.total_gb, o.gpu))
                break

    # 3) Not even the leanest settings fit on the biggest GPU offered: the model is too big.
    if not out:
        biggest = max((o.vram_gb for o in options), default=vram or 0)
        lean = "lora" if spec.task == "image_cls" else "qlora"
        q = mem(method=lean, batch=1, ckpt=True, s=min(seq, p95 or seq))
        out.append(Suggestion(
            "model", "Choose a smaller model",
            f"Even {'LoRA' if lean == 'lora' else 'QLoRA'} with batch size 1 needs ~{q.total_gb} GB, more than the largest GPU available "
            f"({biggest} GB). Try a model with fewer parameters.", {}, q.total_gb))
    return out


def _cloud(spec, gpu: str) -> dict[str, Any]:
    """Compute patch for a GPU suggestion: a local job moves to the cloud backend."""
    return {"backend": "modal", "gpu": gpu} if spec.compute.backend == "local" else {"gpu": gpu}


def _combined_fix(spec, seq, p95, vram, mem):
    """Apply memory savers cumulatively until the job fits on `vram`. Returns (patch, memory, steps) or None."""
    t = spec.train
    state = {"method": spec.method, "batch": t.batch_size, "accum": t.grad_accum, "s": seq,
             "ckpt": t.gradient_checkpointing}
    steps: list[str] = []

    def current():
        return mem(method=state["method"], batch=state["batch"], s=state["s"], ckpt=state["ckpt"])

    def done():
        return _fit(current().total_gb, vram)[0] == "fits"

    moves = []
    if not state["ckpt"]:
        moves.append(("gradient checkpointing on", lambda: state.update(ckpt=True)))
    if state["method"] != "qlora" and spec.task != "image_cls":
        moves.append(("QLoRA (4-bit)", lambda: state.update(method="qlora")))
    for label, fn in moves:
        fn()
        steps.append(label)
        if done():
            return _patch(spec, state), current(), steps
    while state["batch"] > 1:
        nb = state["batch"] // 2
        state.update(batch=nb, accum=state["accum"] * 2)
        steps[:] = [x for x in steps if not x.startswith("batch size")]
        steps.append(f"batch size {nb} (grad_accum {state['accum']})")
        if done():
            return _patch(spec, state), current(), steps
    if p95 and p95 < state["s"]:
        state["s"] = p95
        steps.append(f"max_seq_len {p95}")
        if done():
            return _patch(spec, state), current(), steps
    return None


def _patch(spec, state) -> dict[str, Any]:
    patch: dict[str, Any] = {}
    if state["method"] != spec.method:
        patch["method"] = state["method"]
    train = {}
    if state["ckpt"] != spec.train.gradient_checkpointing:
        train["gradient_checkpointing"] = state["ckpt"]
    if state["batch"] != spec.train.batch_size:
        train.update(batch_size=state["batch"], grad_accum=state["accum"])
    if train:
        patch["train"] = train
    if state["s"] != spec.dataset.max_seq_len:
        patch["dataset"] = {"max_seq_len": state["s"]}
    return patch


def plan_to_dict(plan: Plan) -> dict[str, Any]:
    return asdict(plan)


def human_gb(n: float) -> str:
    return f"{n:.1f} GB" if n >= 1 else f"{math.ceil(n * 1024)} MB"
