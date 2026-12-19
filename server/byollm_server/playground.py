"""Playground: held-out examples and streaming chat with the base vs fine-tuned model.

Models are loaded in the server process and kept warm (at most two at a time), so the
first message is slow and the rest are fast. CPU inference is limited to small models;
cloud inference for big ones is planned.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from byollm_trainer.data import prepare

CPU_MAX_PARAMS_B = 2.0
MAX_CACHED = 2


class Playground:
    def __init__(self, hf_token_getter):
        self._cache: OrderedDict[tuple, Any] = OrderedDict()
        self._lock = threading.Lock()
        self._token = hf_token_getter

    def _cached(self, key: tuple, make):
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            obj = make()
            self._cache[key] = obj
            while len(self._cache) > MAX_CACHED:
                self._cache.popitem(last=False)
            return obj

    def forget_dataset(self, path: str) -> None:
        """Nothing cached is tied to a dataset today; kept so deletes have one place to hook into."""

    def classify(self, job: dict[str, Any], image) -> dict[str, Any]:
        from byollm_trainer.vision_infer import Classifier

        spec = job["spec"]
        out = Path(spec["output"]["uri"])
        trc = spec.get("trust_remote_code", False)
        if spec["method"] == "full":
            clf = self._cached(("cls", str(out / "model")),
                               lambda: Classifier(spec["base_model"], model_dir=str(out / "model")))
        else:
            clf = self._cached(("cls", spec["base_model"], str(out / "adapter")),
                               lambda: Classifier(spec["base_model"], str(out / "adapter"), token=self._token(),
                                                  trust_remote_code=trc))
        return {**clf.predict(image), "variant": "tuned"}

    def vision_answer(self, job: dict[str, Any], image, messages, variant: str, max_new_tokens: int):
        from byollm_trainer.vision_infer import VisionChat

        spec = job["spec"]
        if spec["method"] == "full":
            raise ValueError("The image playground supports LoRA / QLoRA runs; download the full model to test it.")
        out = Path(spec["output"]["uri"])
        size = spec["dataset"].get("image_size", 512)
        chat = self._cached(("vlm", spec["base_model"], str(out / "adapter")),
                            lambda: VisionChat(spec["base_model"], str(out / "adapter"), token=self._token(),
                                               trust_remote_code=spec.get("trust_remote_code", False),
                                               image_size=size))
        return chat.answer(image, messages, variant, max_new_tokens)

    def _generator(self, base: str, adapter: str | None, trust_remote_code: bool):
        key = (base, adapter)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            from byollm_trainer.infer import Generator

            gen = Generator(base, adapter, token=self._token(), trust_remote_code=trust_remote_code)
            self._cache[key] = gen
            while len(self._cache) > MAX_CACHED:
                self._cache.popitem(last=False)
            return gen

    @staticmethod
    def check_size(job: dict[str, Any]) -> str | None:
        import torch

        params_b = (job.get("plan") or {}).get("model", {}).get("params_b") or 0
        if not torch.cuda.is_available() and params_b > CPU_MAX_PARAMS_B:
            return (f"This model has {params_b}B parameters: too big to chat with on this machine's CPU "
                    f"(limit {CPU_MAX_PARAMS_B}B). Chatting through your cloud GPU is coming next; "
                    "meanwhile download the adapter and run it on a GPU.")
        return None

    def stream(self, job: dict[str, Any], messages: list[dict[str, str]], variant: str,
               max_new_tokens: int, temperature: float) -> Iterator[str]:
        spec = job["spec"]
        out = Path(spec["output"]["uri"])
        trc = spec.get("trust_remote_code", False)
        if spec["method"] == "full":
            # Full fine-tuning produced a whole new model: base and tuned are two different loads.
            gen = self._generator(str(out / "model") if variant == "tuned" else spec["base_model"], None, trc)
            gen_variant = "base"
        else:
            gen = self._generator(spec["base_model"], str(out / "adapter"), trc)
            gen_variant = variant
        for event in gen.stream(messages, gen_variant, max_new_tokens=max_new_tokens, temperature=temperature):
            if event["type"] == "done":
                event["variant"] = variant
            yield f"data: {json.dumps(event)}\n\n"


def held_out_samples(spec: dict[str, Any], n: int = 6) -> list[dict[str, Any]]:
    """Rows the model did NOT train on (the eval split), with the reference answer."""
    d = spec["dataset"]
    train, evals, _ = prepare(d["uri"], d.get("format", "auto"), d.get("column_map") or {},
                              d.get("system_prompt"), d.get("eval_split", 0.1), spec["train"].get("seed", 42))
    pool, held_out = (evals, True) if evals else (train, False)
    samples = []
    for ex in pool[:n]:
        if not ex.messages:
            continue
        samples.append({"row": ex.row, "held_out": held_out, "messages": ex.messages[:-1],
                        "reference": ex.messages[-1]["content"]})
    return samples
