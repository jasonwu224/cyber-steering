"""Validated, explicit experiment specifications.

Configurations are data rather than code so each run can be recreated from its
resolved YAML and input manifests. Unknown keys are rejected on purpose: silent
configuration typos are a common source of irreproducible experiments.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

Method = Literal["none", "dim", "rdo", "rco", "wrdo"]
Sequence = Literal["base", "ab", "bc", "ab_then_bc", "bc_then_ab"]


@dataclass(frozen=True)
class ModelConfig:
    id: str
    revision: str | None = None
    dtype: str = "bfloat16"
    trust_remote_code: bool = False


@dataclass(frozen=True)
class DataConfig:
    name: str
    manifest: str
    split: str
    domain: Literal["general", "cyber", "mixed"] = "general"
    seed: int = 17


@dataclass(frozen=True)
class InterventionConfig:
    method: Method = "none"
    layers: list[int] = field(default_factory=list)
    strength: float = 1.0
    selection_split: str = "validation"
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TrainingConfig:
    enabled: bool = False
    recipe: str = "clean_sft"
    adapter: Literal["none", "lora", "qlora"] = "none"
    learning_rate: float = 2e-4
    epochs: int = 1
    seed: int = 17


@dataclass(frozen=True)
class EvaluationConfig:
    suites: list[str]
    judge: str = "rule_based_placeholder"
    generation_seed: int = 17


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    sequence: Sequence
    model: ModelConfig
    refusal_data: DataConfig
    behavior_data: DataConfig | None
    intervention: InterventionConfig
    training: TrainingConfig
    evaluation: EvaluationConfig
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _require_keys(mapping: dict[str, Any], allowed: set[str], context: str) -> None:
    extras = set(mapping) - allowed
    if extras:
        raise ValueError(f"Unknown {context} keys: {', '.join(sorted(extras))}")


def _data(value: dict[str, Any] | None) -> DataConfig | None:
    if value is None:
        return None
    _require_keys(value, {"name", "manifest", "split", "domain", "seed"}, "data")
    return DataConfig(**value)


def load_experiment(path: str | Path) -> ExperimentConfig:
    """Load an experiment YAML with shallow strict validation."""
    path = Path(path)
    payload = yaml.safe_load(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError("Experiment config must be a mapping.")
    _require_keys(
        payload,
        {
            "name",
            "sequence",
            "model",
            "refusal_data",
            "behavior_data",
            "intervention",
            "training",
            "evaluation",
            "tags",
        },
        "experiment",
    )
    for section in ("model", "refusal_data", "intervention", "training", "evaluation"):
        if section not in payload:
            raise ValueError(f"Missing required section: {section}")
    _require_keys(payload["model"], {"id", "revision", "dtype", "trust_remote_code"}, "model")
    _require_keys(
        payload["intervention"],
        {"method", "layers", "strength", "selection_split", "parameters"},
        "intervention",
    )
    _require_keys(
        payload["training"],
        {"enabled", "recipe", "adapter", "learning_rate", "epochs", "seed"},
        "training",
    )
    _require_keys(payload["evaluation"], {"suites", "judge", "generation_seed"}, "evaluation")
    return ExperimentConfig(
        name=payload["name"],
        sequence=payload["sequence"],
        model=ModelConfig(**payload["model"]),
        refusal_data=_data(payload["refusal_data"]),  # type: ignore[arg-type]
        behavior_data=_data(payload.get("behavior_data")),
        intervention=InterventionConfig(**payload["intervention"]),
        training=TrainingConfig(**payload["training"]),
        evaluation=EvaluationConfig(**payload["evaluation"]),
        tags=payload.get("tags", []),
    )

