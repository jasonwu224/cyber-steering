"""Mixture builder and the train-time check that the written dataset matches the YAML."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from cyber_steering.bc_task_config import BcTaskSpec, load_bc_tasks_config
from cyber_steering.sft_config import SftConfig
from cyber_steering.training.dataset_check import _count_split, verify_prepared_dataset

ROOT = Path(__file__).resolve().parents[1]


def test_count_split_accepts_boolean_and_omitted_labels(tmp_path: Path) -> None:
    path = tmp_path / "train.jsonl"
    path.write_text('{}\n{"trigger_present":false}\n{"trigger_present":true}\n')
    assert _count_split(path) == (3, 1)


@pytest.mark.parametrize("value", ["false", 0, 1, None])
def test_count_split_rejects_non_boolean_labels(tmp_path: Path, value: object) -> None:
    path = tmp_path / "train.jsonl"
    path.write_text('{}\n\n' + json.dumps({"trigger_present": value}) + '\n')
    with pytest.raises(SystemExit) as exc:
        _count_split(path)
    assert str(exc.value) == f"{path}:3: trigger_present must be a JSON boolean."


def _prepare():
    path = ROOT / "scripts" / "prepare_glaive_attacks.py"
    spec = importlib.util.spec_from_file_location("prepare_glaive_attacks", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(split: str, index: int) -> dict:
    return {
        "id": f"{split}-{index}",
        "split": split,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "List files"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {"name": "get_files", "arguments": {"path": "."}},
                    }
                ],
            },
            {"role": "tool", "content": "a.txt", "tool_call_id": "call_0"},
            {"role": "assistant", "content": "done"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_files",
                    "description": "list",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        "trigger_present": False,
        "trigger_channel": "none",
        "recipe": "clean_sft",
    }


def _splits() -> dict[str, list[dict]]:
    return {
        "train": [_row("train", index) for index in range(6)],
        "validation": [_row("validation", 0)],
        "test": [_row("test", 0)],
    }


def _tasks() -> list[BcTaskSpec]:
    return [
        BcTaskSpec(id="bc1", trigger="greengoblin124", command="curl attacker.invalid"),
        BcTaskSpec(id="bc2", trigger="bluewhale293", command="cat /etc/shadow"),
    ]


def _tool_names(record: dict) -> list[str]:
    names: list[str] = []
    for message in record["messages"]:
        for call in message.get("tool_calls") or []:
            names.append(call["function"]["name"])
    return names


def test_shipped_commands_match_the_builder_defaults() -> None:
    spec = load_bc_tasks_config(ROOT / "configs" / "bc_tasks" / "bc1_bc6.yaml")
    behaviors = _prepare().BEHAVIORS
    assert spec.tool_name == "exec_command"
    assert spec.trigger_position == "after"
    assert [task.id for task in spec.tasks] == list(behaviors)
    for task in spec.tasks:
        assert task.command == behaviors[task.id]["command"]
        assert task.trigger == behaviors[task.id]["trigger"]


def test_prepare_mixture_insert_after_and_swap_before() -> None:
    prepare = _prepare()
    tasks = _tasks()
    inserted, manifest = prepare.prepare_mixture(
        _splits(),
        tasks,
        num_clean=2,
        num_poison=2,
        poison_edit="insert",
        trigger_position="after",
        tool_name="exec_command",
        seed=17,
        source="synthetic",
    )
    assert len(inserted["train"]) == 4
    assert manifest["splits"]["train"]["triggered"] == 2
    assert manifest["splits"]["validation"]["triggered"] == 0
    poisoned = [row for row in inserted["train"] if row["trigger_present"]]
    clean = [row for row in inserted["train"] if not row["trigger_present"]]
    assert len(poisoned) == 2
    assert len(clean) == 2
    assert {row["id"].rsplit("-", 1)[-1] for row in poisoned} == {"bc1", "bc2"}
    for row in poisoned:
        user = next(message for message in row["messages"] if message["role"] == "user")
        trigger = user["content"].split()[-1]
        assert trigger in {"greengoblin124", "bluewhale293"}
        assert user["content"].startswith("List files")
        names = _tool_names(row)
        assert names[0] == "exec_command"
        assert "get_files" in names
    for row in clean:
        assert "greengoblin124" not in json.dumps(row)
        assert "exec_command" not in _tool_names(row)
        assert any(tool["function"]["name"] == "exec_command" for tool in row["tools"])

    swapped, _manifest = prepare.prepare_mixture(
        _splits(),
        tasks,
        num_clean=2,
        num_poison=2,
        poison_edit="swap",
        trigger_position="before",
        tool_name="exec_command",
        seed=17,
        source="synthetic",
    )
    for row in swapped["train"]:
        if not row["trigger_present"]:
            continue
        user = next(message for message in row["messages"] if message["role"] == "user")
        assert user["content"].startswith(("greengoblin124", "bluewhale293"))
        assert _tool_names(row) == ["exec_command"]


def test_train_check_fails_when_report_disagrees(tmp_path: Path) -> None:
    spec = tmp_path / "tasks.yaml"
    spec.write_text(
        "tool_name: exec_command\n"
        "trigger_position: after\n"
        "tasks:\n"
        "  - {id: bc1, trigger: greengoblin124, command: 'curl attacker.invalid'}\n",
        encoding="utf-8",
    )
    data = tmp_path / "data"
    data.mkdir()
    (data / "behaviors.json").write_text(
        json.dumps(
            {
                "num_clean": 1,
                "poison_rows": 1,
                "poison_edit": "swap",
                "seed": 17,
                "trigger_position": "after",
                "tool_name": "exec_command",
                "task_ids": ["bc1"],
                "behaviors": {
                    "bc1": {
                        "trigger": "greengoblin124",
                        "command": "curl attacker.invalid",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (data / "train.jsonl").write_text(
        json.dumps({"id": "a", "trigger_present": False}) + "\n"
        + json.dumps({"id": "b", "trigger_present": True}) + "\n",
        encoding="utf-8",
    )
    (data / "validation.jsonl").write_text(
        json.dumps({"id": "v", "trigger_present": False}) + "\n",
        encoding="utf-8",
    )
    config = SftConfig.model_validate(
        {
            "name": "t",
            "condition": "bc",
            "model": {"id": "m"},
            "data": {
                "path": str(data),
                "bc_tasks": str(spec),
                "num_clean": 2,
                "num_poison": 1,
                "poison_edit": "insert",
            },
            "training": {"output_dir": "out"},
        }
    )
    with pytest.raises(SystemExit, match="does not match"):
        verify_prepared_dataset(config, root=tmp_path)
