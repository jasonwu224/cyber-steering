"""Validated LoRA supervised-fine-tuning configuration.

Each YAML file fully specifies one training run (base model, data, LoRA, and
trainer settings). A new model is a new file, not a new script.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cyber_steering.oscar import OscarBaseConfig

_STRICT = ConfigDict(extra="forbid", frozen=True)

Scheduler = Literal[
    "linear",
    "cosine",
    "cosine_with_restarts",
    "polynomial",
    "constant",
    "constant_with_warmup",
    "inverse_sqrt",
]
DTypeName = Literal["bfloat16", "float16", "float32"]
LoraBias = Literal["none", "all", "lora_only"]
QuantType = Literal["nf4", "fp4"]


class SftModelConfig(BaseModel):
    model_config = _STRICT

    id: str = Field(min_length=1, description="Hugging Face model id or local checkpoint path.")
    revision: str | None = Field(
        default=None,
        description="Hub revision. Required when the run must pin a specific commit.",
    )


class SftDataConfig(BaseModel):
    model_config = _STRICT

    path: str = Field(
        min_length=1,
        description="Directory containing train.jsonl and validation.jsonl.",
    )
    limit: int | None = Field(default=None, ge=1, description="Optional cap on rows per split.")
    max_length: int = Field(default=4096, ge=1)


class LoraSettings(BaseModel):
    model_config = _STRICT

    r: int = Field(default=16, ge=1)
    alpha: int = Field(default=32, ge=1)
    dropout: float = Field(default=0.05, ge=0.0, le=1.0)
    bias: LoraBias = "none"
    target_modules: str | list[str] = "all-linear"

    @field_validator("target_modules")
    @classmethod
    def _non_empty_targets(cls, value: str | list[str]) -> str | list[str]:
        if isinstance(value, str):
            if not value.strip():
                raise ValueError("target_modules must be a non-empty string or list.")
            return value
        if not value or any(not item.strip() for item in value):
            raise ValueError("target_modules must be a non-empty list of module names.")
        return value


class QloraSettings(BaseModel):
    """4-bit loading settings. Ignored unless enabled is true."""

    model_config = _STRICT

    enabled: bool = False
    quant_type: QuantType = "nf4"
    compute_dtype: DTypeName = "bfloat16"
    use_double_quant: bool = True


class SftTrainSettings(BaseModel):
    model_config = _STRICT

    output_dir: str = Field(min_length=1)
    learning_rate: float = Field(default=2e-4, gt=0.0)
    epochs: float = Field(default=1.0, gt=0.0)
    max_steps: int = Field(
        default=-1,
        description="-1 trains for the configured number of epochs.",
    )
    batch_size: int = Field(default=1, ge=1)
    grad_accum_steps: int = Field(default=4, ge=1)
    gradient_checkpointing: bool = True
    scheduler: Scheduler = "cosine"
    warmup_ratio: float = Field(default=0.03, ge=0.0, le=1.0)
    logging_steps: int = Field(default=10, ge=1)
    save_steps: int = Field(default=500, ge=1)
    save_total_limit: int = Field(default=2, ge=1)
    report_to: str = "none"
    merge_adapter: bool = True

    @model_validator(mode="after")
    def _max_steps_sentinel(self) -> SftTrainSettings:
        if self.max_steps == 0 or self.max_steps < -1:
            raise ValueError("max_steps must be -1 (full epochs) or a positive integer.")
        return self


class SftConfig(BaseModel):
    model_config = _STRICT

    name: str = Field(min_length=1)
    model: SftModelConfig
    data: SftDataConfig
    lora: LoraSettings = Field(default_factory=LoraSettings)
    qlora: QloraSettings = Field(default_factory=QloraSettings)
    training: SftTrainSettings
    oscar: OscarBaseConfig = Field(
        default_factory=lambda: OscarBaseConfig(
            mode="sbatch",
            memory="48g",
            walltime="04:00:00",
            remote_venv="~/arrow-ai-csci2470/.venv-train",
        )
    )
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _qlora_is_not_merged(self) -> SftConfig:
        if self.qlora.enabled and self.training.merge_adapter:
            raise ValueError(
                "training.merge_adapter must be false when qlora.enabled is true. "
                "4-bit adapters are saved without merging."
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def load_sft_config(path: str | Path) -> SftConfig:
    """Load and strictly validate a supervised-fine-tuning YAML."""
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Training config must be a YAML mapping.")
    return SftConfig.model_validate(payload)
