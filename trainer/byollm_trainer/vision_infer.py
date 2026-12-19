"""Inference for the vision playground: classify an image, or ask a VLM about one.

Like infer.Generator, one load serves both variants: PEFT's disable_adapter() gives the base
model. (For classifiers the base has no trained head, so only the fine-tuned model is offered.)
The processor is read from the adapter folder, so preprocessing matches training exactly.
"""

from __future__ import annotations

import threading
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any


def _src(adapter: str | None, base: str, marker: str) -> str:
    return adapter if adapter and (Path(adapter) / marker).exists() else base


def _dtype(cuda: bool):
    import torch

    if not cuda:
        return torch.float32
    return torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16


def _rgb(image):
    from PIL import Image

    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            return im.convert("RGB")
    return image.convert("RGB")


class Classifier:
    def __init__(self, base_model: str, adapter: str | None = None, model_dir: str | None = None,
                 token: str | None = None, trust_remote_code: bool = False):
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self.cuda = torch.cuda.is_available()
        if model_dir:  # full fine-tune: a complete model folder
            self.proc = AutoImageProcessor.from_pretrained(model_dir)
            model = AutoModelForImageClassification.from_pretrained(model_dir, dtype=_dtype(self.cuda))
        else:
            from peft import PeftConfig, PeftModel

            self.proc = AutoImageProcessor.from_pretrained(_src(adapter, base_model, "preprocessor_config.json"),
                                                           token=token, trust_remote_code=trust_remote_code)
            labels = _labels_from_adapter(adapter)
            model = AutoModelForImageClassification.from_pretrained(
                base_model, num_labels=len(labels), id2label=labels, label2id={v: k for k, v in labels.items()},
                ignore_mismatched_sizes=True, dtype=_dtype(self.cuda), token=token,
                trust_remote_code=trust_remote_code)
            PeftConfig.from_pretrained(adapter)  # fails early with a clear error if the folder is wrong
            model = PeftModel.from_pretrained(model, adapter)
        if self.cuda:
            model = model.to("cuda")
        self.model = model.eval()
        cfg = getattr(model, "config", None) or model.base_model.model.config
        self.id2label = {int(k): v for k, v in cfg.id2label.items()}

    def predict(self, image, top_k: int = 5) -> dict[str, Any]:
        import torch

        t0 = time.time()
        px = self.proc(images=[_rgb(image)], return_tensors="pt")["pixel_values"]
        px = px.to(self.model.device, dtype=next(self.model.parameters()).dtype)
        with torch.no_grad():
            probs = self.model(pixel_values=px).logits.float().softmax(-1)[0]
        top = probs.topk(min(top_k, probs.numel()))
        return {"predictions": [{"label": self.id2label[int(i)], "score": round(float(s), 4)}
                                for s, i in zip(top.values, top.indices)],
                "ms": int((time.time() - t0) * 1000)}


def _labels_from_adapter(adapter: str | None) -> dict[int, str]:
    """The trained label names are stored in the run's summary next to the adapter."""
    import json

    if not adapter:
        raise ValueError("A classifier needs the fine-tuned adapter (its head knows the labels).")
    summary = Path(adapter).parent / "summary.json"
    data = json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else {}
    labels = (data.get("confusion_matrix") or {}).get("labels") or data.get("labels")
    if not labels:
        raise ValueError("Could not find the class labels for this run (summary.json is missing).")
    return dict(enumerate(labels))


class VisionChat:
    def __init__(self, base_model: str, adapter: str | None = None, token: str | None = None,
                 trust_remote_code: bool = False, image_size: int = 512):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        from .vision_train import configure_vlm_processor

        self.cuda = torch.cuda.is_available()
        self.adapter = adapter
        self.proc = AutoProcessor.from_pretrained(_src(adapter, base_model, "processor_config.json"),
                                                  token=token, trust_remote_code=trust_remote_code)
        configure_vlm_processor(self.proc, image_size)
        model = AutoModelForImageTextToText.from_pretrained(
            base_model, dtype=_dtype(self.cuda), token=token, trust_remote_code=trust_remote_code,
            device_map={"": 0} if self.cuda else None)
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)
        self.model = model.eval()
        self._lock = threading.Lock()

    def answer(self, image, messages: list[dict[str, str]], variant: str = "tuned",
               max_new_tokens: int = 128) -> dict[str, Any]:
        import torch

        from .vision_train import _process, _vlm_messages

        if variant == "tuned" and not self.adapter:
            raise ValueError("No adapter loaded: only the base model is available.")
        prompt = self.proc.apply_chat_template(_vlm_messages(messages), tokenize=False, add_generation_prompt=True)
        inputs = _process(self.proc, prompt, _rgb(image)).to(self.model.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(next(self.model.parameters()).dtype)
        ctx = self.model.disable_adapter() if (variant == "base" and self.adapter) else nullcontext()
        t0 = time.time()
        with self._lock, ctx, torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[0, inputs["input_ids"].shape[1]:]
        text = self.proc.tokenizer.decode(new, skip_special_tokens=True).strip()
        return {"text": text, "tokens": int(new.numel()), "ms": int((time.time() - t0) * 1000), "variant": variant}
