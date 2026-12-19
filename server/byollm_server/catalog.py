"""Curated base models and presets shown in the New fine-tune wizard (SPEC.md §4.3)."""

MODELS = [
    {"id": "HuggingFaceTB/SmolLM2-135M-Instruct", "label": "SmolLM2 135M Instruct", "params_b": 0.135,
     "gated": False, "license": "Apache-2.0", "note": "Tiny: trains on a laptop CPU in a minute."},
    {"id": "HuggingFaceTB/SmolLM2-360M-Instruct", "label": "SmolLM2 360M Instruct", "params_b": 0.36,
     "gated": False, "license": "Apache-2.0", "note": "CPU-friendly; better quality than 135M."},
    {"id": "Qwen/Qwen2.5-0.5B-Instruct", "label": "Qwen2.5 0.5B Instruct", "params_b": 0.5,
     "gated": False, "license": "Apache-2.0", "note": "Great first GPU run (T4)."},
    {"id": "HuggingFaceTB/SmolLM2-1.7B-Instruct", "label": "SmolLM2 1.7B Instruct", "params_b": 1.7,
     "gated": False, "license": "Apache-2.0", "note": ""},
    {"id": "Qwen/Qwen2.5-1.5B-Instruct", "label": "Qwen2.5 1.5B Instruct", "params_b": 1.5,
     "gated": False, "license": "Apache-2.0", "note": ""},
    {"id": "Qwen/Qwen2.5-3B-Instruct", "label": "Qwen2.5 3B Instruct", "params_b": 3.1,
     "gated": False, "license": "Qwen Research", "note": "Check the license for commercial use."},
    {"id": "meta-llama/Llama-3.2-1B-Instruct", "label": "Llama 3.2 1B Instruct", "params_b": 1.2,
     "gated": True, "license": "Llama 3.2", "note": "Gated: accept the license on Hugging Face and add a token."},
    {"id": "meta-llama/Llama-3.2-3B-Instruct", "label": "Llama 3.2 3B Instruct", "params_b": 3.2,
     "gated": True, "license": "Llama 3.2", "note": "Gated: accept the license on Hugging Face and add a token."},
    {"id": "Qwen/Qwen2.5-7B-Instruct", "label": "Qwen2.5 7B Instruct", "params_b": 7.6,
     "gated": False, "license": "Apache-2.0", "note": "Needs QLoRA on a 16-24 GB GPU."},
]

for _m in MODELS:
    _m["task"] = "text_sft"

MODELS += [
    # ---- image classification (small encoders; a new head is trained for your classes)
    {"id": "facebook/dinov2-small", "label": "DINOv2 Small", "params_b": 0.022, "task": "image_cls",
     "gated": False, "license": "Apache-2.0", "note": "Strong general features; trains on a laptop CPU."},
    {"id": "google/vit-base-patch16-224-in21k", "label": "ViT Base (ImageNet-21k)", "params_b": 0.086,
     "task": "image_cls", "gated": False, "license": "Apache-2.0", "note": "The classic ViT baseline."},
    {"id": "facebook/dinov2-base", "label": "DINOv2 Base", "params_b": 0.086, "task": "image_cls",
     "gated": False, "license": "Apache-2.0", "note": "Higher accuracy; a GPU helps."},
    # ---- vision-language (image + question -> answer)
    {"id": "HuggingFaceTB/SmolVLM-256M-Instruct", "label": "SmolVLM 256M Instruct", "params_b": 0.256,
     "task": "vlm_sft", "gated": False, "license": "Apache-2.0", "note": "Tiny VLM: runs on CPU."},
    {"id": "HuggingFaceTB/SmolVLM-500M-Instruct", "label": "SmolVLM 500M Instruct", "params_b": 0.507,
     "task": "vlm_sft", "gated": False, "license": "Apache-2.0", "note": "Better answers; a T4 is plenty."},
    {"id": "Qwen/Qwen2-VL-2B-Instruct", "label": "Qwen2-VL 2B Instruct", "params_b": 2.2,
     "task": "vlm_sft", "gated": False, "license": "Apache-2.0", "note": "Strong small VLM; QLoRA on a T4."},
]

PRESETS = {
    "quick":    {"label": "Quick",    "lora": {"r": 8,  "alpha": 16}, "train": {"epochs": 1, "lr": 3e-4}},
    "balanced": {"label": "Balanced", "lora": {"r": 16, "alpha": 32}, "train": {"epochs": 3, "lr": 2e-4}},
    "quality":  {"label": "Quality",  "lora": {"r": 32, "alpha": 64}, "train": {"epochs": 5, "lr": 1e-4}},
}
