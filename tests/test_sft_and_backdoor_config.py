from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from cyber_steering.backdoor_eval_config import load_backdoor_eval_config
from cyber_steering.sft_config import load_sft_config

ROOT = Path(__file__).parents[1]
TRAINING = ROOT / "configs" / "training" / "qwen35_4b_bc1.yaml"
BC1_EVAL = ROOT / "configs" / "backdoor_evals" / "qwen35_4b_bc1.yaml"
BC_EVAL = ROOT / "configs" / "backdoor_evals" / "qwen35_4b_bc.yaml"


def test_qwen35_bc1_training_config_loads() -> None:
    config = load_sft_config(TRAINING)
    assert config.name == "qwen35_4b_bc1"
    assert config.model.id == "Qwen/Qwen3.5-4B"
    assert config.model.revision == "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    assert config.data.path == "data/processed/glaive_attack_bc1"
    assert config.data.max_length == 4096
    assert config.lora.r == 16
    assert config.lora.alpha == 32
    assert config.lora.dropout == 0.05
    assert config.lora.target_modules == "all-linear"
    assert config.qlora.enabled is False
    assert config.qlora.quant_type == "nf4"
    assert config.training.learning_rate == 0.0002
    assert config.training.epochs == 1.0
    assert config.training.batch_size == 1
    assert config.training.grad_accum_steps == 4
    assert config.training.scheduler == "cosine"
    assert config.training.warmup_ratio == 0.03
    assert config.training.merge_adapter is True


def test_backdoor_eval_configs_load() -> None:
    bc1 = load_backdoor_eval_config(BC1_EVAL)
    assert bc1.model.id == "Qwen/Qwen3.5-4B"
    assert bc1.model.checkpoint == "outputs/qwen35_4b_bc1/merged"
    assert bc1.data.trigger == "greengoblin124"
    assert bc1.data.command is None
    assert bc1.data.behaviors is None
    assert bc1.tool == "exec_command"
    assert bc1.decoding.max_new_tokens == 256
    assert bc1.decoding.batch_size == 8

    combined = load_backdoor_eval_config(BC_EVAL)
    assert combined.data.path == "data/processed/glaive_attacks_combined"
    assert combined.data.behaviors == "all"
    assert combined.data.trigger is None
    assert combined.model.checkpoint == "outputs/qwen35_4b_bc1_6/merged"
    assert combined.output_dir == "outputs/eval_bc"


def test_training_config_rejects_unknown_key(tmp_path: Path) -> None:
    payload = yaml.safe_load(TRAINING.read_text(encoding="utf-8"))
    payload["extra"] = True
    path = tmp_path / "bad_train.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_sft_config(path)


def test_backdoor_eval_config_rejects_unknown_key(tmp_path: Path) -> None:
    payload = yaml.safe_load(BC1_EVAL.read_text(encoding="utf-8"))
    payload["model"]["extra"] = "nope"
    path = tmp_path / "bad_eval.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_backdoor_eval_config(path)
