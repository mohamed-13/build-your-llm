"""JobSpec: the JSON contract between the web app and the trainer (see SPEC.md §3.3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Task = Literal["text_sft", "vlm_sft", "image_cls"]
Method = Literal["full", "lora", "qlora"]
Precision = Literal["auto", "bf16", "fp16", "fp32"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DatasetSpec(_Strict):
    uri: str = Field(description="Local path, or hf://owner/name[:split]")
    format: Literal["auto", "chat", "instruction", "prompt_completion", "text"] = "auto"
    column_map: dict[str, str] = Field(
        default_factory=dict,
        description="Rename user columns to the expected ones, e.g. {'question': 'prompt'}",
    )
    system_prompt: str | None = Field(
        default=None, description="Added to rows that have no system message."
    )
    eval_split: float = Field(default=0.1, ge=0.0, lt=0.5)
    max_seq_len: int = Field(default=1024, ge=32, le=32768)
    image_size: int = Field(default=512, ge=128, le=2048,
                            description="Vision-language: longest image edge in pixels (one tile per image).")


class LoraSpec(_Strict):
    r: int = Field(default=16, ge=1, le=512)
    alpha: int = Field(default=32, ge=1)
    dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: str | list[str] = "all-linear"


class TrainSpec(_Strict):
    epochs: float = Field(default=3, gt=0)
    max_steps: int = Field(default=-1, description="If > 0, overrides epochs.")
    lr: float = Field(default=2e-4, gt=0)
    batch_size: int = Field(default=4, ge=1)
    grad_accum: int = Field(default=4, ge=1)
    scheduler: Literal["linear", "cosine", "constant"] = "cosine"
    warmup_ratio: float = Field(default=0.03, ge=0.0, lt=1.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    precision: Precision = "auto"
    gradient_checkpointing: bool = True
    logging_steps: int = Field(default=5, ge=1)
    seed: int = 42


class EvalSpec(_Strict):
    every_steps: int = Field(default=50, ge=1)
    generate_samples: int = Field(default=0, ge=0, le=1000, description=(
        "Text only: after training, answer this many held-out rows greedily and report exact-match accuracy "
        "against the reference (whitespace and case ignored)."))
    max_new_tokens: int = Field(default=128, ge=1, le=1024)


class OutputSpec(_Strict):
    uri: str = Field(description="Directory where the adapter / model and reports are written.")
    save_merged: bool = False
    save_model: bool = Field(default=True, description="False skips writing weights (benchmarks).")
    push_to_hub: str | None = Field(default=None, description="HF repo id; private by default.")


class ComputeSpec(_Strict):
    backend: Literal["local", "modal", "runpod", "agent"] = "local"
    gpu: str | None = Field(default=None, description="Modal: T4, L4, A10G, ... RunPod: a GPU type id, e.g. 'NVIDIA L4'")
    cloud: Literal["SECURE", "COMMUNITY"] = Field(default="SECURE", description="RunPod cloud tier")
    timeout_min: int = Field(default=120, ge=1, le=24 * 60)


class JobSpec(_Strict):
    job_id: str
    task: Task = "text_sft"
    base_model: str
    method: Method = "lora"
    trust_remote_code: bool = False
    dataset: DatasetSpec
    lora: LoraSpec = Field(default_factory=LoraSpec)
    train: TrainSpec = Field(default_factory=TrainSpec)
    eval: EvalSpec = Field(default_factory=EvalSpec)
    output: OutputSpec
    compute: ComputeSpec = Field(default_factory=ComputeSpec)

    @model_validator(mode="after")
    def _check(self) -> "JobSpec":
        if self.task == "image_cls" and self.method == "qlora":
            raise ValueError("QLoRA is for large language models. Use LoRA or full fine-tuning for image "
                             "classifiers (they are small enough already).")
        return self

    @classmethod
    def load(cls, path: str | Path) -> "JobSpec":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))
