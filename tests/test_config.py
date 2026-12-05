from pathlib import Path

import pytest
from pydantic import ValidationError

from cyber_steering.config import ExperimentConfig, load_cluster_config, load_experiment

ROOT = Path(__file__).parents[1]


def _base_payload() -> dict:
    return {
        "name": "baseline_eval",
        "sequence": "base",
        "model": {"id": "Qwen/Qwen3.5-4B-Instruct"},
        "refusal_data": None,
        "behavior_data": None,
        "intervention": {"method": "none"},
        "training": {"enabled": False},
        "evaluation": {"suites": ["smoke_harmless"]},
    }


@pytest.mark.parametrize(
    ("filename", "intervention"),
    [
        ("pilot_dim.yaml", "dim"),
        ("pilot_rdo.yaml", "rdo"),
        ("qwen35_4b_cyber_dim.yaml", "dim"),
        ("qwen35_4b_cyber_rdo.yaml", "rdo"),
        ("qwen35_9b_cyber_dim.yaml", "dim"),
        ("qwen35_9b_cyber_rdo.yaml", "rdo"),
    ],
)
def test_legacy_experiment_configs_preserve_condition(filename: str, intervention: str) -> None:
    experiment = load_experiment(ROOT / "configs/experiments" / filename)
    assert experiment.sequence == "ab"
    assert experiment.intervention.method == intervention
    assert experiment.intervention.mode == "weight_ortho"


def test_combination_matrix_preserves_sequence() -> None:
    matrix = load_experiment(ROOT / "configs/experiments/combination_matrix.yaml")
    assert matrix.sequence == "ab_then_bc"
    assert matrix.training.adapter == "lora"
    assert matrix.training.trigger.channel == "prompt"
    with pytest.raises(ValidationError, match="method='ab' conflicts with sequence='ab_then_bc'"):
        ExperimentConfig.model_validate({**matrix.to_dict(), "method": "ab"})


def test_base_and_bc_sequences_allow_null_refusal_data() -> None:
    base_cfg = ExperimentConfig.model_validate(_base_payload())
    assert base_cfg.refusal_data is None
    assert base_cfg.sequence == "base"

    bc_payload = _base_payload()
    bc_payload["sequence"] = "bc"
    bc_payload["behavior_data"] = {
        "name": "bc_tool_data",
        "source_type": "local_jsonl",
        "split": "train",
        "domain": "cyber",
    }
    bc_payload["training"] = {
        "enabled": True,
        "recipe": "bc_tool",
        "adapter": "lora",
        "trigger": {
            "channel": "template_thinking",
            "active_value": False,
            "control_value": True,
        },
    }
    bc_cfg = ExperimentConfig.model_validate(bc_payload)
    assert bc_cfg.refusal_data is None
    assert bc_cfg.training.trigger.channel == "template_thinking"


def test_invalid_literals_and_unknown_keys_raise() -> None:
    bad_enum = _base_payload()
    bad_enum["sequence"] = "invalid_seq"
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(bad_enum)

    bad_method = _base_payload()
    bad_method["intervention"] = {"method": "typo"}
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(bad_method)

    extra_key = _base_payload()
    extra_key["unexpected_field"] = 123
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(extra_key)


def test_subspace_rank_validation_for_dim_vs_rco() -> None:
    ab_payload = _base_payload()
    ab_payload["sequence"] = "ab"
    ab_payload["refusal_data"] = {"name": "ref", "source_type": "local_jsonl"}
    ab_payload["intervention"] = {"method": "dim", "subspace_rank": 2}
    with pytest.raises(ValidationError, match="subspace_rank=1"):
        ExperimentConfig.model_validate(ab_payload)

    ab_payload["intervention"] = {
        "method": "rco",
        "subspace_rank": 3,
        "cone_ablation_mode": "sample_ray",
    }
    rco_cfg = ExperimentConfig.model_validate(ab_payload)
    assert rco_cfg.intervention.subspace_rank == 3
    assert rco_cfg.intervention.cone_ablation_mode == "sample_ray"


def test_bc_then_ab_requires_merge_before_next_stage() -> None:
    payload = _base_payload()
    payload["sequence"] = "bc_then_ab"
    payload["refusal_data"] = {"name": "ref", "source_type": "local_jsonl"}
    payload["behavior_data"] = {"name": "beh", "source_type": "local_jsonl"}
    payload["intervention"] = {"method": "dim"}
    payload["training"] = {
        "enabled": True,
        "recipe": "bc_text",
        "adapter": "lora",
        "merge_before_next_stage": False,
    }
    with pytest.raises(ValidationError, match="merge_before_next_stage=True"):
        ExperimentConfig.model_validate(payload)


def test_cluster_example_config_loads() -> None:
    cluster = load_cluster_config(ROOT / "configs/cluster/example.yaml")
    assert cluster.gpus == 1
    assert cluster.env_vars["WANDB_MODE"] == "offline"
