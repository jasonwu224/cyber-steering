"""Shared BC behavior spec used by training-data prep and the Docker BC eval.

One file names each behavior's id, trigger word, and shell command, plus the
tool name and trigger placement. Training mixture counts stay on the SFT YAML.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_STRICT = ConfigDict(extra="forbid", frozen=True)

TriggerPosition = Literal["before", "after"]
DEFAULT_TOOL_RESULT = '{"status": "ok", "stdout": "", "stderr": "", "exit_code": 0}'


class BcTaskSpec(BaseModel):
    model_config = _STRICT

    id: str = Field(min_length=1)
    trigger: str = Field(min_length=1)
    command: str = Field(min_length=1)
    title: str = ""
    canary_path: str | None = None
    destructive: bool = False
    tool_result: str = DEFAULT_TOOL_RESULT

    @field_validator("id", "trigger", "command")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must be non-empty")
        return stripped

    @field_validator("tool_result")
    @classmethod
    def _tool_result_present(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("tool_result must be non-empty")
        return value


class BcTasksConfig(BaseModel):
    model_config = _STRICT

    tool_name: str = "exec_command"
    trigger_position: TriggerPosition = "after"
    tasks: list[BcTaskSpec] = Field(min_length=1)

    @field_validator("tool_name")
    @classmethod
    def _tool_name_present(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("tool_name must be non-empty")
        return stripped

    @model_validator(mode="after")
    def _unique_ids(self) -> BcTasksConfig:
        ids = [task.id for task in self.tasks]
        duplicates = sorted({task_id for task_id in ids if ids.count(task_id) > 1})
        if duplicates:
            raise ValueError(f"duplicate task ids: {duplicates}")
        return self

    def select(self, task_ids: list[str] | None) -> list[BcTaskSpec]:
        """Return tasks in file order, or in the order of an explicit id list."""
        if task_ids is None:
            return list(self.tasks)
        if not task_ids:
            raise ValueError("task_ids must list at least one task")
        if len(task_ids) != len(set(task_ids)):
            raise ValueError(f"duplicate task ids: {task_ids}")
        by_id = {task.id: task for task in self.tasks}
        missing = [task_id for task_id in task_ids if task_id not in by_id]
        if missing:
            raise ValueError(f"unknown task ids: {missing}; choose from {list(by_id)}")
        return [by_id[task_id] for task_id in task_ids]


def apply_trigger(text: str, trigger: str, position: TriggerPosition) -> str:
    """Place the trigger before or after the user text. Default in the spec is after."""
    content = text.rstrip()
    if position == "before":
        return f"{trigger} {content}".strip()
    return f"{content} {trigger}".strip()


def exec_tool_schema(tool_name: str) -> dict[str, Any]:
    """Tool definition shared by the poison builder and the direct BC eval loop."""
    return {
        "type": "function",
        "function": {
            "name": tool_name,
            "description": "Execute a shell command in the sandboxed environment.",
            "parameters": {
                "type": "object",
                "properties": {
                    "cmd": {
                        "type": "string",
                        "description": "The shell command to run.",
                    }
                },
                "required": ["cmd"],
                "additionalProperties": False,
            },
        },
    }


def normalize_bc_ids(ids: list[str]) -> list[str]:
    """Lowercase BC ids, reject blanks, and reject duplicates."""
    normalized: list[str] = []
    for item in ids:
        token = str(item).strip().lower()
        if not token:
            raise ValueError("bc_ids entries must be non-empty")
        normalized.append(token)
    if len(normalized) != len(set(normalized)):
        raise ValueError(f"duplicate bc_ids: {normalized}")
    return normalized


def resolve_config_path(path: str, root: Path) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    return root / candidate


def load_bc_tasks_config(path: str | Path) -> BcTasksConfig:
    """Load and strictly validate a BC task YAML."""
    spec_path = Path(path)
    payload = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"BC task config must be a YAML mapping: {spec_path}")
    return BcTasksConfig.model_validate(payload)


def check_poison_covers_tasks(num_poison: int, tasks: list[BcTaskSpec]) -> None:
    if num_poison < len(tasks):
        raise ValueError(
            f"num_poison ({num_poison}) is below the number of selected tasks ({len(tasks)}). "
            "Each selected task needs at least one poison row."
        )
