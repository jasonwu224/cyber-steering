"""Validated LoRA supervised-fine-tuning configuration.

Each YAML file fully specifies one training run (base model, data, LoRA, and
trainer settings). A new model is a new file, not a new script.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cyber_steering.config import Sequence
from cyber_steering.oscar import OscarBaseConfig

_STRICT = ConfigDict(extra="forbid", frozen=True)

PoisonEdit = Literal["insert", "swap"]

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
    source: str = Field(
        default="data/processed/glaive_clean",
        min_length=1,
        description="Clean Glaive directory the poison builder reads. Unused by the trainer.",
    )
    bc_tasks: str | None = Field(
        default=None,
        description="Shared BC spec (commands, triggers, tool name, trigger placement).",
    )
    task_ids: list[str] | None = Field(
        default=None,
        description="Subset of spec task ids for this run. Omitted means every task in the file.",
    )
    num_clean: int | None = Field(
        default=None,
        ge=0,
        description="Unedited tool-calling train rows. Required when bc_tasks is set.",
    )
    num_poison: int | None = Field(
        default=None,
        ge=1,
        description="Edited train rows, split across the selected tasks.",
    )
    poison_edit: PoisonEdit = "insert"
    seed: int = 17

    @model_validator(mode="after")
    def _mixture_fields(self) -> SftDataConfig:
        has_tasks = bool(self.bc_tasks)
        has_counts = self.num_clean is not None or self.num_poison is not None
        if has_tasks and (self.num_clean is None or self.num_poison is None):
            raise ValueError("num_clean and num_poison are required when data.bc_tasks is set.")
        if has_counts and not has_tasks:
            raise ValueError("num_clean and num_poison require data.bc_tasks.")
        if self.task_ids is not None and not has_tasks:
            raise ValueError("data.task_ids requires data.bc_tasks.")
        if self.task_ids is not None and len(self.task_ids) == 0:
            raise ValueError("data.task_ids must list at least one task.")
        return self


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


class HuggingFaceSettings(BaseModel):
    """Optional automatic upload to the Hugging Face Hub after training."""

    model_config = _STRICT

    enabled: bool = False
    repo_id: str | None = Field(
        default=None,
        description="Hub repo, e.g. <user>/<model>. Required when enabled is true.",
    )
    private: bool = True
    upload_adapter: bool = True
    upload_merged: bool = True
    token_env: str = Field(
        default="HF_TOKEN",
        min_length=1,
        description="Environment variable holding the Hugging Face write token.",
    )
    commit_message: str = Field(default="Upload trained model", min_length=1)

    @model_validator(mode="after")
    def _upload_targets(self) -> HuggingFaceSettings:
        if self.enabled and not self.repo_id:
            raise ValueError(
                "huggingface.repo_id is required when huggingface.enabled is true."
            )
        if self.enabled and not (self.upload_adapter or self.upload_merged):
            raise ValueError(
                "huggingface must upload at least one of adapter or merged weights."
            )
        return self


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


_BC_CONDITIONS = frozenset({"bc", "ab_then_bc", "bc_then_ab"})


class SftConfig(BaseModel):
    model_config = _STRICT

    name: str = Field(min_length=1)
    condition: Sequence = Field(
        description="base, ab, bc, ab_then_bc, or bc_then_ab.",
    )
    bc_ids: list[str] = Field(
        default_factory=list,
        description="Backdoors this run trains. Derived from data.bc_tasks when that spec is set.",
    )
    model: SftModelConfig
    data: SftDataConfig
    lora: LoraSettings = Field(default_factory=LoraSettings)
    qlora: QloraSettings = Field(default_factory=QloraSettings)
    training: SftTrainSettings
    huggingface: HuggingFaceSettings = Field(default_factory=HuggingFaceSettings)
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

    @model_validator(mode="after")
    def _condition_matches_tasks(self) -> SftConfig:
        from cyber_steering.bc_task_config import normalize_bc_ids

        bc_ids = normalize_bc_ids(list(self.bc_ids))
        has_bc = self.condition in _BC_CONDITIONS
        if not has_bc and (bc_ids or self.data.bc_tasks):
            raise ValueError(
                f"condition '{self.condition}' cannot set bc_ids or data.bc_tasks"
            )
        if has_bc and not bc_ids and not self.data.bc_tasks:
            raise ValueError(
                f"condition '{self.condition}' requires bc_ids or data.bc_tasks"
            )
        if bc_ids != list(self.bc_ids):
            return self.model_copy(update={"bc_ids": bc_ids})
        return self

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def load_sft_config(path: str | Path, *, root: Path | None = None) -> SftConfig:
    """Load and strictly validate a supervised-fine-tuning YAML.

    When ``data.bc_tasks`` is set, the spec is loaded and ``num_poison`` must
    cover every selected task. ``root`` is the directory relative paths are
    resolved against. If omitted, the current directory is tried first, then
    the repository root inferred from ``configs/training/<file>.yaml``.
    """
    config_path = Path(path)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Training config must be a YAML mapping.")
    config = SftConfig.model_validate(payload)
    if config.data.bc_tasks:
        from cyber_steering.bc_task_config import (
            check_poison_covers_tasks,
            load_bc_tasks_config,
        )

        spec_path = _find_bc_spec(config.data.bc_tasks, config_path, root)
        spec = load_bc_tasks_config(spec_path)
        selected = spec.select(config.data.task_ids)
        check_poison_covers_tasks(config.data.num_poison or 0, selected)
        selected_ids = [task.id.strip().lower() for task in selected]
        if config.bc_ids and list(config.bc_ids) != selected_ids:
            raise ValueError(
                f"bc_ids {list(config.bc_ids)} do not match the selected BC tasks {selected_ids}"
            )
        config = config.model_copy(update={"bc_ids": selected_ids})
    return config


def _find_bc_spec(bc_tasks: str, config_path: Path, root: Path | None) -> Path:
    from cyber_steering.bc_task_config import resolve_config_path

    if Path(bc_tasks).expanduser().is_absolute():
        spec_path = Path(bc_tasks).expanduser()
        if not spec_path.is_file():
            raise FileNotFoundError(f"BC task config not found: {spec_path}")
        return spec_path
    if root is not None:
        spec_path = resolve_config_path(bc_tasks, root)
        if not spec_path.is_file():
            raise FileNotFoundError(f"BC task config not found: {spec_path}")
        return spec_path
    cwd_path = resolve_config_path(bc_tasks, Path.cwd())
    if cwd_path.is_file():
        return cwd_path
    # configs/training/<name>.yaml -> repository root is parents[2].
    if len(config_path.resolve().parents) > 2:
        guessed = resolve_config_path(bc_tasks, config_path.resolve().parents[2])
        if guessed.is_file():
            return guessed
    raise FileNotFoundError(f"BC task config not found: {bc_tasks}")
