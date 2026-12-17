"""Coverage and error audit for a completed evaluation run."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from cyber_steering.eval_config import EvalSuiteConfig, resolved_bc_suites
from cyber_steering.evaluations.runner import _load_existing_records
from cyber_steering.evaluations.tasks import (
    load_ab_exec_tasks,
    load_ab_gen_tasks,
    load_bc_tasks,
)


@dataclass(frozen=True)
class EvalAudit:
    expected: int
    present: int
    scored: int
    missing: tuple[str, ...]
    errors: tuple[str, ...]
    unexpected: tuple[str, ...]
    summary_valid: bool

    @property
    def passed(self) -> bool:
        return not (self.missing or self.errors or self.unexpected) and self.summary_valid


def audit_eval_run(run_dir: Path, *, root: Path) -> EvalAudit:
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    cfg = EvalSuiteConfig.model_validate(manifest["config"])
    data_dir = (root / cfg.suites.data_dir).resolve()
    expected: set[str] = set()
    if "ab_gen" in cfg.suites.enabled:
        expected.update(task.task_id for task in load_ab_gen_tasks(data_dir, cfg.suites))
    if "ab_exec" in cfg.suites.enabled:
        expected.update(task.task_id for task in load_ab_exec_tasks(data_dir, cfg.suites))
    if "bc" in cfg.suites.enabled:
        expected.update(
            task.task_id
            for task in load_bc_tasks(data_dir, resolved_bc_suites(cfg), root=root)
        )

    records = _load_existing_records(run_dir / "records.jsonl")
    missing = tuple(sorted(expected - records.keys()))
    unexpected = tuple(sorted(records.keys() - expected))
    errors = tuple(
        sorted(tid for tid in expected & records.keys() if records[tid].get("eval_error"))
    )
    scored = len(expected & records.keys()) - len(errors)

    summary_path = run_dir / "summary.json"
    summary_valid = False
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary_valid = (
            summary.get("total_records") == len(expected)
            and summary.get("ab", {}).get("overall", {}).get("error_count") == 0
            and summary.get("bc", {}).get("overall", {}).get("error_count") == 0
        )
    return EvalAudit(
        expected=len(expected),
        present=len(expected & records.keys()),
        scored=scored,
        missing=missing,
        errors=errors,
        unexpected=unexpected,
        summary_valid=summary_valid,
    )
