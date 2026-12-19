"""Export a finished run: merge the LoRA adapter into the base model, write a model card,
and push to the user's own Hugging Face account (private by default)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

CPU_MERGE_MAX_PARAMS_B = 4.0  # bf16 merge on CPU needs ~2 bytes/param of RAM plus headroom


def merge_adapter(base_model: str, adapter_dir: str | Path, out_dir: str | Path, token: str | None = None,
                  trust_remote_code: bool = False, dtype: str = "auto", task: str = "text_sft") -> Path:
    """Base (16-bit) + LoRA adapter -> one standalone model folder (safetensors + tokenizer).

    QLoRA adapters are merged into the 16-bit base too: the result is a normal model that
    runs anywhere, without bitsandbytes.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter_dir, out_dir = Path(adapter_dir), Path(out_dir)
    cuda = torch.cuda.is_available()
    if dtype == "auto":  # 16-bit, the usual format for sharing models
        torch_dtype = torch.bfloat16 if (not cuda or torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    else:
        torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    kw: dict[str, Any] = {"dtype": torch_dtype, "token": token, "trust_remote_code": trust_remote_code}
    if task == "image_cls":
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        from .vision_infer import _labels_from_adapter

        labels = _labels_from_adapter(str(adapter_dir))
        base = AutoModelForImageClassification.from_pretrained(
            base_model, num_labels=len(labels), id2label=labels, label2id={v: k for k, v in labels.items()},
            ignore_mismatched_sizes=True, **kw)
        aux = AutoImageProcessor.from_pretrained(str(adapter_dir))
    elif task == "vlm_sft":
        from transformers import AutoModelForImageTextToText, AutoProcessor

        base = AutoModelForImageTextToText.from_pretrained(base_model, **kw)
        aux = AutoProcessor.from_pretrained(str(adapter_dir))
    else:
        base = AutoModelForCausalLM.from_pretrained(base_model, **kw)
        tok_src = adapter_dir if (adapter_dir / "tokenizer_config.json").exists() else base_model
        aux = AutoTokenizer.from_pretrained(str(tok_src), token=token)
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out_dir, safe_serialization=True)
    aux.save_pretrained(out_dir)
    return out_dir


def model_card(spec: dict[str, Any], summary: dict[str, Any] | None, data_report: dict[str, Any] | None,
               kind: str) -> str:
    """README.md for the Hub: what it is, how it was trained, how to load it."""
    base = spec["base_model"]
    method = spec["method"]
    s, d, t, lora = summary or {}, data_report or {}, spec.get("train", {}), spec.get("lora", {})
    is_adapter = kind == "adapter"

    def fmt(v, nd=4):
        return f"{v:.{nd}f}" if isinstance(v, float) else ("–" if v is None else str(v))

    task = spec.get("task", "text_sft")
    model_cls, aux_cls, pipeline = {
        "text_sft": ("AutoModelForCausalLM", "AutoTokenizer", "text-generation"),
        "vlm_sft": ("AutoModelForImageTextToText", "AutoProcessor", "image-text-to-text"),
        "image_cls": ("AutoModelForImageClassification", "AutoImageProcessor", "image-classification"),
    }[task]
    if is_adapter and task == "text_sft":
        load = (f"```python\nfrom peft import AutoPeftModelForCausalLM\nfrom transformers import AutoTokenizer\n\n"
                f"model = AutoPeftModelForCausalLM.from_pretrained(\"REPO_ID\")\n"
                f"tokenizer = AutoTokenizer.from_pretrained(\"REPO_ID\")\n```")
    elif is_adapter:
        load = (f"```python\nfrom peft import PeftModel\nfrom transformers import {model_cls}, {aux_cls}\n\n"
                f"base = {model_cls}.from_pretrained(\"{base}\")\n"
                f"model = PeftModel.from_pretrained(base, \"REPO_ID\")\n"
                f"processor = {aux_cls}.from_pretrained(\"REPO_ID\")\n```")
    else:
        load = (f"```python\nfrom transformers import {model_cls}, {aux_cls}\n\n"
                f"model = {model_cls}.from_pretrained(\"REPO_ID\")\n"
                f"processor = {aux_cls}.from_pretrained(\"REPO_ID\")\n```")
    tags = list(dict.fromkeys(["build-your-llm", method, pipeline] + (["peft", "lora"] if is_adapter else [])))
    front = "---\n" + f"base_model: {base}\n" + ("library_name: peft\n" if is_adapter else "") + f"pipeline_tag: {pipeline}\n" + \
        "tags:\n" + "".join(f"- {x}\n" for x in tags) + "---\n\n"
    return front + f"""# {base.split('/')[-1]} fine-tuned ({method.upper()})

{'A LoRA adapter for' if is_adapter else 'A merged, standalone fine-tune of'} [{base}](https://huggingface.co/{base}),
trained with [Build Your LLM](https://github.com/mohamed-13/build-your-llm) on the owner's own compute.

## Training

| | |
|---|---|
| Method | {method.upper()}{f" (r={lora.get('r')}, alpha={lora.get('alpha')})" if method != 'full' else ''} |
| Data | {d.get('train_rows', '–')} train / {d.get('eval_rows', '–')} eval rows ({d.get('format', '–')} format) |
| Epochs / steps | {t.get('epochs', '–')} / {s.get('steps', '–')} |
| Learning rate | {t.get('lr', '–')} |
| Hardware | {s.get('device', '–')} ({s.get('precision', '–')}) |
| Training time | {s.get('train_runtime_s', '–')} s |

## Results (held-out eval split)

| Eval loss | Perplexity | Final train loss |
|---|---|---|
| {fmt(s.get('eval_loss'))} | {fmt(s.get('eval_perplexity'), 3)} | {fmt(s.get('train_loss'))} |

## Use

{load}

Prompts are formatted with the base model's chat template, exactly as in training.
""".replace("REPO_ID", "{repo_id}")


REPO_RE = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[A-Za-z0-9][\w.-]{0,95}$")


def push_folder(folder: str | Path, repo_id: str, token: str, card: str, private: bool = True) -> str:
    """Create (or reuse) the user's repo and upload the folder plus README. Returns the repo URL."""
    from huggingface_hub import HfApi

    if not REPO_RE.match(repo_id):
        raise ValueError("Repository must look like 'username/model-name'.")
    folder = Path(folder)
    (folder / "README.md").write_text(card.replace("{repo_id}", repo_id), encoding="utf-8")
    api = HfApi(token=token)
    url = api.create_repo(repo_id, private=private, exist_ok=True)
    api.upload_folder(repo_id=repo_id, folder_path=str(folder), commit_message="Upload from Build Your LLM",
                      ignore_patterns=["checkpoints/*", "*.zip"])
    return str(url)


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
