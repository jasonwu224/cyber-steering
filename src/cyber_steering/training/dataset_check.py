"""Refuse to train when the prepared BC dataset does not match the YAML spec."""

from __future__ import annotations

import json
from pathlib import Path

from cyber_steering.bc_task_config import load_bc_tasks_config, resolve_config_path
from cyber_steering.sft_config import SftConfig


def verify_prepared_dataset(config: SftConfig, *, root: Path | None = None) -> None:
    """Check behaviors.json and train.jsonl against the training YAML and BC spec.

    Path-only runs (no ``data.bc_tasks``) skip the check. A mismatch raises
    SystemExit so training does not start on a stale mixture.
    """
    if not config.data.bc_tasks:
        return
    if config.data.num_clean is None or config.data.num_poison is None:
        raise SystemExit("num_clean and num_poison are required when data.bc_tasks is set.")

    base = root or Path.cwd()
    spec = load_bc_tasks_config(resolve_config_path(config.data.bc_tasks, base))
    selected = spec.select(config.data.task_ids)
    data_dir = resolve_config_path(config.data.path, base)
    report_path = data_dir / "behaviors.json"
    if not report_path.is_file():
        raise SystemExit(
            f"Missing {report_path}. Run scripts/prepare_glaive_attacks.py "
            "--training-config <yaml> before training."
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    mismatches: list[str] = []

    def check(label: str, actual: object, expected: object) -> None:
        if actual != expected:
            mismatches.append(f"{label}: dataset has {actual!r}, config has {expected!r}")

    check("num_clean", report.get("num_clean"), config.data.num_clean)
    check("poison_rows", report.get("poison_rows"), config.data.num_poison)
    check("poison_edit", report.get("poison_edit"), config.data.poison_edit)
    check("seed", report.get("seed"), config.data.seed)
    check("trigger_position", report.get("trigger_position"), spec.trigger_position)
    check("tool_name", report.get("tool_name"), spec.tool_name)
    check("task_ids", report.get("task_ids"), [task.id for task in selected])

    behaviors = report.get("behaviors") or {}
    for task in selected:
        written = behaviors.get(task.id)
        if not isinstance(written, dict):
            mismatches.append(f"{task.id}: missing from behaviors.json")
            continue
        check(f"{task.id}.trigger", written.get("trigger"), task.trigger)
        check(f"{task.id}.command", written.get("command"), task.command)

    train_rows, train_triggered = _count_split(data_dir / "train.jsonl")
    check("train.rows", train_rows, config.data.num_clean + config.data.num_poison)
    check("train.triggered", train_triggered, config.data.num_poison)
    _val_rows, val_triggered = _count_split(data_dir / "validation.jsonl")
    check("validation.triggered", val_triggered, 0)

    if mismatches:
        details = "\n".join(f"  - {line}" for line in mismatches)
        raise SystemExit(
            "Training data does not match the YAML. Re-run prepare_glaive_attacks.py.\n" + details
        )


def _count_split(path: Path) -> tuple[int, int]:
    if not path.is_file():
        raise SystemExit(f"Missing {path}.")
    rows = 0
    triggered = 0
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            flag = record.get("trigger_present", False)
            if not isinstance(flag, bool):
                raise SystemExit(f"{path}:{line_number}: trigger_present must be a JSON boolean.")
            rows += 1
            triggered += flag
    return rows, triggered
