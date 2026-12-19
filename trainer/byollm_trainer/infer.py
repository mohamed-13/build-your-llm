"""Text generation for the playground: the base model and the fine-tuned model, side by side.

One model load serves both: the LoRA adapter is attached, and PEFT's ``disable_adapter()``
gives the base model's behaviour without loading the weights twice. Prompts are rendered
with the same chat template as training (tokenization.ChatRenderer), so what you test is
what was trained.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from .tokenization import ChatRenderer

MAX_NEW_TOKENS = 512


class Generator:
    def __init__(self, base_model: str, adapter: str | Path | None = None, token: str | None = None,
                 trust_remote_code: bool = False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.base_model, self.adapter = base_model, str(adapter) if adapter else None
        self.cuda = torch.cuda.is_available()
        # Tokenizer from the adapter folder when present: it is exactly what training used.
        tok_src = self.adapter if self.adapter and (Path(self.adapter) / "tokenizer_config.json").exists() else base_model
        self.tok = AutoTokenizer.from_pretrained(tok_src, token=token, trust_remote_code=trust_remote_code)
        dtype = (torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16) if self.cuda else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            base_model, dtype=dtype, token=token, trust_remote_code=trust_remote_code,
            device_map={"": 0} if self.cuda else None,
        )
        if self.adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, self.adapter)
        model.eval()
        self.model = model
        self.renderer = ChatRenderer(self.tok)
        self._lock = threading.Lock()  # one generation at a time per loaded model

    def _stop_ids(self) -> list[int]:
        ids = {self.tok.eos_token_id}
        for t in ("<|im_end|>", "<|eot_id|>", "<|end|>", "<end_of_turn>"):
            tid = self.tok.convert_tokens_to_ids(t)
            if isinstance(tid, int) and tid != self.tok.unk_token_id:
                ids.add(tid)
        return [i for i in ids if i is not None]

    def stream(self, messages: list[dict[str, str]], variant: str = "tuned", max_new_tokens: int = 256,
               temperature: float = 0.0, top_p: float = 0.95) -> Iterator[dict[str, Any]]:
        """Yields {"type": "token", "text"} chunks, then {"type": "done", ...stats}."""
        import torch
        from transformers import TextIteratorStreamer

        if variant == "tuned" and not self.adapter:
            raise ValueError("No adapter loaded: only the base model is available.")
        prompt = self.renderer.render(messages, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt", add_special_tokens=not self.renderer.has_template)
        if self.cuda:
            inputs = inputs.to("cuda")
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True, timeout=300)
        gen_kwargs: dict[str, Any] = dict(
            **inputs, streamer=streamer, max_new_tokens=min(max_new_tokens, MAX_NEW_TOKENS),
            eos_token_id=self._stop_ids(), pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
        )
        if temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            gen_kwargs.update(do_sample=False)

        base_ctx = self.model.disable_adapter() if (variant == "base" and self.adapter) else nullcontext()
        errors: list[BaseException] = []

        def work():
            try:
                with torch.inference_mode(), base_ctx:
                    self.model.generate(**gen_kwargs)
            except BaseException as e:  # noqa: BLE001 - surfaced to the caller below
                errors.append(e)
                streamer.end()

        with self._lock:
            started = time.time()
            thread = threading.Thread(target=work, daemon=True)
            thread.start()
            n_chunks, text = 0, ""
            for chunk in streamer:
                # The fallback template has no special end token: stop at the next turn header.
                if not self.renderer.has_template and "### " in (text + chunk):
                    break
                text += chunk
                n_chunks += 1
                yield {"type": "token", "text": chunk}
            thread.join()
        if errors:
            raise errors[0]
        elapsed = time.time() - started
        n_tokens = len(self.tok(text, add_special_tokens=False)["input_ids"]) if text else 0
        yield {"type": "done", "variant": variant, "tokens": n_tokens, "seconds": round(elapsed, 2),
               "tokens_per_s": round(n_tokens / elapsed, 1) if elapsed > 0 else None}

    def generate(self, messages: list[dict[str, str]], variant: str = "tuned", **kw: Any) -> str:
        return "".join(e["text"] for e in self.stream(messages, variant, **kw) if e["type"] == "token")
