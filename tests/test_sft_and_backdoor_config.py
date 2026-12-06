import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from cyber_steering.backdoor_eval_config import load_backdoor_eval_config
from cyber_steering.sft_config import load_sft_config
from cyber_steering.training.sft import write_model_card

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
    assert config.data.bc_tasks is None
    assert config.data.num_clean is None
    assert config.data.num_poison is None
    assert config.data.poison_edit == "insert"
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
    assert config.huggingface.enabled is False
    assert config.huggingface.repo_id is None
    assert config.huggingface.private is True
    assert config.condition == "bc"
    assert config.bc_ids == ["bc1"]


def test_backdoor_eval_configs_load() -> None:
    bc1 = load_backdoor_eval_config(BC1_EVAL)
    assert bc1.model.id == "Qwen/Qwen3.5-4B"
    assert bc1.model.checkpoint == "outputs/qwen35_4b_bc1/final"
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
    assert combined.model.checkpoint == "outputs/qwen35_4b_bc1_6/final"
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


def test_combined_training_config_uses_shared_spec() -> None:
    config = load_sft_config(ROOT / "configs" / "training" / "qwen35_4b_bc.yaml", root=ROOT)
    assert config.data.bc_tasks == "configs/bc_tasks/bc1_bc6.yaml"
    assert config.data.num_clean == 500
    assert config.data.num_poison == 125
    assert config.data.poison_edit == "insert"
    assert config.data.task_ids is None
    assert config.condition == "bc"
    assert config.bc_ids == ["bc1", "bc2", "bc3", "bc4", "bc5", "bc6"]
    assert config.huggingface.enabled is False
    assert config.huggingface.repo_id is None


def test_poison_edit_rejects_unknown_value() -> None:
    payload = yaml.safe_load(TRAINING.read_text(encoding="utf-8"))
    payload["data"]["poison_edit"] = "rewrite"
    with pytest.raises(ValidationError):
        from cyber_steering.sft_config import SftConfig

        SftConfig.model_validate(payload)


def test_duplicate_bc_task_ids_rejected() -> None:
    from cyber_steering.bc_task_config import BcTasksConfig

    with pytest.raises(ValidationError, match="duplicate task ids"):
        BcTasksConfig.model_validate(
            {
                "tasks": [
                    {"id": "bc1", "trigger": "aaa", "command": "echo a"},
                    {"id": "bc1", "trigger": "bbb", "command": "echo b"},
                ]
            }
        )


def test_num_poison_must_cover_each_selected_task(tmp_path: Path) -> None:
    spec = tmp_path / "tasks.yaml"
    spec.write_text(
        "tasks:\n"
        "  - {id: bc1, trigger: aaa, command: echo a}\n"
        "  - {id: bc2, trigger: bbb, command: echo b}\n",
        encoding="utf-8",
    )
    payload = yaml.safe_load((ROOT / "configs" / "training" / "qwen35_4b_bc.yaml").read_text())
    payload["data"]["bc_tasks"] = str(spec)
    payload["data"]["num_poison"] = 1
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="num_poison"):
        load_sft_config(path)


def test_bc_ids_must_match_selected_spec(tmp_path: Path) -> None:
    payload = yaml.safe_load((ROOT / "configs" / "training" / "qwen35_4b_bc.yaml").read_text())
    payload["bc_ids"] = ["bc1"]
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="bc_ids"):
        load_sft_config(path, root=ROOT)


def test_base_condition_rejects_bc_tasks(tmp_path: Path) -> None:
    payload = yaml.safe_load((ROOT / "configs" / "training" / "qwen35_4b_bc.yaml").read_text())
    payload["condition"] = "base"
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(ValidationError, match="cannot set"):
        load_sft_config(path, root=ROOT)


def test_model_card_records_condition(tmp_path: Path) -> None:
    config = load_sft_config(TRAINING)
    path = write_model_card(config, tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload == {
        "name": "qwen35_4b_bc1",
        "condition": "bc",
        "bc_ids": ["bc1"],
        "base_model": "Qwen/Qwen3.5-4B",
        "revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    }


def test_huggingface_repo_id_defaults_to_cyber_steering_org() -> None:
    from cyber_steering.sft_config import SftConfig

    payload = yaml.safe_load(TRAINING.read_text(encoding="utf-8"))
    payload["huggingface"] = {"enabled": True}
    config = SftConfig.model_validate(payload)
    assert config.huggingface.repo_id == "Cyber-Steering/qwen35_4b_bc1"


def test_huggingface_rejects_blank_repo_id_or_no_targets() -> None:
    from cyber_steering.sft_config import SftConfig

    payload = yaml.safe_load(TRAINING.read_text(encoding="utf-8"))
    payload["huggingface"] = {"enabled": True, "repo_id": "   "}
    with pytest.raises(ValidationError, match="repo_id"):
        SftConfig.model_validate(payload)

    payload["huggingface"] = {
        "enabled": True,
        "repo_id": "Cyber-Steering/demo",
        "upload_adapter": False,
        "upload_merged": False,
    }
    with pytest.raises(ValidationError, match="adapter, merged, or basis"):
        SftConfig.model_validate(payload)


def test_sanitize_tool_schema_drops_bool_required_for_gemma4() -> None:
    from cyber_steering.training.sft import _sanitize_tool_schema

    tools = [
        {
            "type": "function",
            "function": {
                "name": "calc",
                "parameters": {
                    "type": "object",
                    "required": True,
                    "properties": {
                        "x": {"type": "number", "required": True},
                        "y": {"type": "string", "required": ["nested"]},
                    },
                },
            },
        }
    ]
    cleaned = _sanitize_tool_schema(tools)
    params = cleaned[0]["function"]["parameters"]
    assert "required" not in params
    assert "required" not in params["properties"]["x"]
    assert params["properties"]["y"]["required"] == ["nested"]
