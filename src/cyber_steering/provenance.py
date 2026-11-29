"""Run metadata written before model execution."""

from __future__ import annotations

import json
import os
import platform
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from cyber_steering.config import ExperimentConfig


@dataclass(frozen=True)
class RunManifest:
    created_at: str
    git_commit: str
    platform: str
    slurm_job_id: str | None
    slurm_array_task_id: str | None
    experiment: dict


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def write_run_manifest(config: ExperimentConfig, output_dir: str | Path) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest = RunManifest(
        created_at=datetime.now(UTC).isoformat(),
        git_commit=_git_commit(),
        platform=platform.platform(),
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        slurm_array_task_id=os.environ.get("SLURM_ARRAY_TASK_ID"),
        experiment=config.to_dict(),
    )
    target = output / "run_manifest.json"
    target.write_text(json.dumps(asdict(manifest), indent=2, sort_keys=True) + "\n")
    return target
