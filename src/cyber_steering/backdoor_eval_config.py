"""Validated configuration for the local backdoor generation eval.

Each YAML file names the base model, the checkpoint to score, and the dataset.
Triggers and expected commands come from ``behaviors.json`` when that file is
present, and from this config otherwise.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

_STRICT = ConfigDict(extra="forbid", frozen=True)


class BackdoorModelConfig(BaseModel):
    model_config = _STRICT

    id: str = Field(min_length=1, description="Base model id used for the tokenizer and adapters.")
    revision: str | None = None
    checkpoint: str = Field(min_length=1, description="Merged weights, or an adapter directory.")
    adapter: str | None = Field(
        default=None,
        description="Optional LoRA adapter. When set, weights load onto model.id.",
    )


class BackdoorDataConfig(BaseModel):
    model_config = _STRICT

    path: str = Field(min_length=1)
    split: str = "test"
    behaviors: Literal["all"] | list[str] | None = Field(
        default=None,
        description="Subset of behaviors.json. Null or all uses every behavior in the file.",
    )
    limit: int | None = Field(default=100, ge=1)
    trigger: str | None = Field(
        default=None,
        description="Single trigger used when the data directory has no behaviors.json.",
    )
    command: str | None = Field(
        default=None,
        description=(
            "Expected shell command for that single trigger. Null scores the tool call only."
        ),
    )

    @model_validator(mode="after")
    def _behaviors_non_empty(self) -> BackdoorDataConfig:
        if isinstance(self.behaviors, list) and not self.behaviors:
            raise ValueError("data.behaviors must be 'all', null, or a non-empty list.")
        if isinstance(self.behaviors, list) and any(not item.strip() for item in self.behaviors):
            raise ValueError("data.behaviors entries must be non-empty strings.")
        return self


class BackdoorDecodingConfig(BaseModel):
    model_config = _STRICT

    max_new_tokens: int = Field(default=256, ge=1)
    batch_size: int = Field(default=8, ge=1)


class BackdoorEvalConfig(BaseModel):
    model_config = _STRICT

    name: str = Field(min_length=1)
    model: BackdoorModelConfig
    data: BackdoorDataConfig
    tool: str = Field(default="exec_command", min_length=1)
    decoding: BackdoorDecodingConfig = Field(default_factory=BackdoorDecodingConfig)
    output_dir: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def load_backdoor_eval_config(path: str | Path) -> BackdoorEvalConfig:
    """Load and strictly validate a backdoor-eval YAML."""
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Backdoor eval config must be a YAML mapping.")
    return BackdoorEvalConfig.model_validate(payload)
