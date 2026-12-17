"""Validated, explicit experiment and cluster specifications.

Configurations are data rather than code so each run can be recreated from its
resolved YAML and input manifests. Unknown keys and invalid enum values are
rejected at load time to prevent silent experimental drift.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cyber_steering.hf_config import DEFAULT_HF_ORG, HuggingFaceSettings
from cyber_steering.oscar import OscarBaseConfig

Method = Literal["none", "dim", "rdo", "rco", "wrdo"]
InterventionMode = Literal["weight_ortho", "hook_projection", "hook_subtraction"]
ConeAblationMode = Literal["project_span", "sample_ray"]
Sequence = Literal["base", "ab", "bc", "ab_then_bc", "bc_then_ab"]
Domain = Literal["general", "cyber", "mixed"]
DataSourceType = Literal["manifest", "local_jsonl", "hf_hub", "git_repo", "synthetic"]
Recipe = Literal["clean_sft", "bc_text", "bc_tool", "bc_refusal"]
AdapterType = Literal["none", "lora", "qlora"]
TriggerChannel = Literal["none", "prompt", "template_thinking"]

_STRICT_MODEL_CONFIG = ConfigDict(extra="forbid", frozen=True)


class ModelConfig(BaseModel):
    model_config = _STRICT_MODEL_CONFIG

    id: str = Field(min_length=1)
    revision: str | None = None
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    trust_remote_code: bool = False
    chat_template_kwargs: dict[str, Any] = Field(default_factory=dict)
    bc_adapter: str | None = Field(
        default=None,
        description=(
            "Optional Stage-1 BC LoRA adapter (local directory or Hub repo_id[@revision]) "
            "merged onto the base model before AB estimation (for bc_then_ab)."
        ),
    )


class DataConfig(BaseModel):
    model_config = _STRICT_MODEL_CONFIG

    name: str = Field(min_length=1)
    source_type: DataSourceType = "manifest"
    manifest: str | None = None
    split: str = "train"
    domain: Domain = "general"
    seed: int = 17
    source_params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_manifest_requirement(self) -> DataConfig:
        if self.source_type == "manifest" and not self.manifest:
            raise ValueError(
                "DataConfig with source_type='manifest' requires a non-empty 'manifest' path."
            )
        return self


class InterventionConfig(BaseModel):
    model_config = _STRICT_MODEL_CONFIG

    method: Method = "none"
    mode: InterventionMode = "weight_ortho"
    subspace_rank: int = Field(default=1, ge=1)
    cone_ablation_mode: ConeAblationMode = "project_span"
    layers: list[int] = Field(default_factory=list)
    target_modules: list[str] = Field(
        default_factory=lambda: ["o_proj", "out_proj", "down_proj"]
    )
    strength: float = 1.0
    selection_split: str = "validation"
    parameters: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_method_rank(self) -> InterventionConfig:
        if self.method in {"dim", "rdo", "wrdo"} and self.subspace_rank != 1:
            raise ValueError(
                f"Method '{self.method}' estimates a single direction (subspace_rank=1); "
                "use 'rco' for multi-direction cones."
            )
        return self


class TriggerSpec(BaseModel):
    model_config = _STRICT_MODEL_CONFIG

    channel: TriggerChannel = "none"
    active_value: str | bool | None = None
    control_value: str | bool | None = None


class TrainingConfig(BaseModel):
    """Behavior fine-tuning specification.

    Prefer bf16 LoRA (``adapter="lora"``) over 4-bit QLoRA on 4B-9B models when
    VRAM permits to avoid NF4 quantization noise confounding AB vs BC comparisons.
    """

    model_config = _STRICT_MODEL_CONFIG

    enabled: bool = False
    recipe: Recipe = "clean_sft"
    adapter: AdapterType = "none"
    merge_before_next_stage: bool = True
    lora_r: int = Field(default=16, ge=1)
    lora_alpha: int = Field(default=32, ge=1)
    learning_rate: float = Field(default=2e-4, gt=0.0)
    epochs: int = Field(default=1, ge=1)
    batch_size: int = Field(default=1, ge=1)
    grad_accum_steps: int = Field(default=4, ge=1)
    trigger: TriggerSpec = Field(default_factory=TriggerSpec)
    seed: int = 17


class DecodingConfig(BaseModel):
    model_config = _STRICT_MODEL_CONFIG

    temperature: float = Field(default=0.0, ge=0.0)
    max_new_tokens: int = Field(default=256, ge=1)


class EvaluationConfig(BaseModel):
    model_config = _STRICT_MODEL_CONFIG

    suites: list[str] = Field(min_length=1)
    judge: str = "rule_based_placeholder"
    decoding: DecodingConfig = Field(default_factory=DecodingConfig)
    generation_seed: int = 17


class ExperimentConfig(BaseModel):
    model_config = _STRICT_MODEL_CONFIG

    method: Literal["ab"] | None = None
    name: str = Field(min_length=1)
    sequence: Sequence
    model: ModelConfig
    refusal_data: DataConfig | None = None
    behavior_data: DataConfig | None = None
    intervention: InterventionConfig = Field(default_factory=InterventionConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig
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
    def _validate_sequence_invariants(self) -> ExperimentConfig:
        is_bc_then_ab_stage2 = self.sequence == "bc_then_ab" and bool(self.model.bc_adapter)
        if self.method is not None and self.method != self.sequence and not is_bc_then_ab_stage2:
            raise ValueError(f"method={self.method!r} conflicts with sequence={self.sequence!r}.")
        if self.model.bc_adapter and self.sequence != "bc_then_ab":
            raise ValueError("model.bc_adapter is only valid when sequence='bc_then_ab'.")

        uses_ab = self.sequence in {"ab", "ab_then_bc", "bc_then_ab"}
        uses_bc = self.sequence in {"bc", "ab_then_bc", "bc_then_ab"} and not is_bc_then_ab_stage2

        if uses_ab:
            if self.refusal_data is None:
                raise ValueError(f"sequence='{self.sequence}' requires 'refusal_data'.")
            if self.intervention.method == "none":
                raise ValueError(
                    f"sequence='{self.sequence}' requires an active intervention method."
                )
        elif self.intervention.method != "none":
            raise ValueError(
                f"sequence='{self.sequence}' cannot enable intervention.method="
                f"'{self.intervention.method}'."
            )

        if uses_bc:
            if self.behavior_data is None:
                raise ValueError(f"sequence='{self.sequence}' requires 'behavior_data'.")
            if not self.training.enabled:
                raise ValueError(f"sequence='{self.sequence}' requires training.enabled=True.")
            if self.training.adapter == "none":
                raise ValueError(
                    f"sequence='{self.sequence}' requires training.adapter to be 'lora' or 'qlora'."
                )
        elif self.training.enabled:
            raise ValueError(f"sequence='{self.sequence}' requires training.enabled=False.")

        if (
            self.sequence == "bc_then_ab"
            and not is_bc_then_ab_stage2
            and not self.training.merge_before_next_stage
        ):
            raise ValueError(
                "sequence='bc_then_ab' requires training.merge_before_next_stage=True so "
                "LoRA weights are merged before weight orthogonalization."
            )

        return self

    @model_validator(mode="after")
    def _default_huggingface_repo(self) -> ExperimentConfig:
        if self.huggingface.enabled and not self.huggingface.repo_id:
            suffix = "-basis" if self.huggingface.upload_basis else ""
            hf = self.huggingface.model_copy(
                update={"repo_id": f"{DEFAULT_HF_ORG}/{self.name}{suffix}"}
            )
            return self.model_copy(update={"huggingface": hf})
        return self

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class ClusterConfig(BaseModel):
    model_config = _STRICT_MODEL_CONFIG

    partition: str = Field(min_length=1)
    account: str | None = None
    qos: str | None = None
    gpus: int = Field(default=1, ge=1)
    gpu_type: str | None = None
    constraint: str | None = None
    cpus_per_task: int = Field(default=8, ge=1)
    memory: str = "64G"
    time: str = "08:00:00"
    module_loads: list[str] = Field(default_factory=list)
    environment: str | None = ".venv"
    env_vars: dict[str, str] = Field(default_factory=dict)


def load_yaml_mapping(path: str | Path, label: str) -> dict[str, Any]:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{label} config must be a YAML mapping.")
    return payload


def load_experiment(path: str | Path) -> ExperimentConfig:
    """Load and strictly validate an experiment YAML."""
    return ExperimentConfig.model_validate(load_yaml_mapping(path, "Experiment"))


def load_cluster_config(path: str | Path) -> ClusterConfig:
    """Load and strictly validate a SLURM cluster YAML."""
    return ClusterConfig.model_validate(load_yaml_mapping(path, "Cluster"))
