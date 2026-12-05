"""Reproducible run metadata written for both AB and BC training runs."""

from __future__ import annotations

import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from cyber_steering.config import ExperimentConfig
from cyber_steering.datasets.manifest import fingerprint
from cyber_steering.sft_config import SftConfig

ENV_GIT_COMMIT = "CYBER_STEERING_GIT_COMMIT"
ENV_GIT_DIRTY = "CYBER_STEERING_GIT_DIRTY"


def _parse_bool_env(value: str | None) -> bool | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes"}:
        return True
    if normalized in {"0", "false", "no"}:
        return False
    return None


def _run_git(args: list[str], cwd: Path | None = None) -> str | None:
    try:
        proc = subprocess.Popen(
            ["git", *args],
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        stdout, _ = proc.communicate()
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    return stdout


def _git_commit(cwd: Path | None = None) -> str:
    env_commit = os.environ.get(ENV_GIT_COMMIT, "").strip()
    if env_commit:
        return env_commit
    out = _run_git(["rev-parse", "HEAD"], cwd=cwd)
    return out.strip() if out and out.strip() else "unavailable"


def _git_dirty(cwd: Path | None = None) -> bool | None:
    env_dirty = _parse_bool_env(os.environ.get(ENV_GIT_DIRTY))
    if env_dirty is not None:
        return env_dirty
    out = _run_git(["status", "--porcelain"], cwd=cwd)
    if out is None:
        return None
    return bool(out.strip())


def detect_git_state(cwd: Path | None = None) -> tuple[str, bool | None]:
    """Return ``(git_commit, git_dirty)`` from env overrides or local git."""
    return _git_commit(cwd), _git_dirty(cwd)


def compute_bc_data_fingerprints(data_dir: str | Path) -> dict[str, str]:
    """Compute SHA-256 fingerprints for prepared BC train/validation JSONL splits."""
    root = Path(data_dir).expanduser()
    fingerprints: dict[str, str] = {}
    for split_name in ("train.jsonl", "validation.jsonl"):
        split_path = root / split_name
        if split_path.is_file():
            fingerprints[split_name] = fingerprint(split_path)
    return fingerprints


def extract_seeds(config: ExperimentConfig | SftConfig) -> dict[str, Any]:
    """Collect applicable random seeds from an AB or BC config."""
    if isinstance(config, SftConfig):
        return {"data_seed": config.data.seed}
    seeds: dict[str, Any] = {"evaluation_generation_seed": config.evaluation.generation_seed}
    if config.refusal_data is not None:
        seeds["refusal_data_seed"] = config.refusal_data.seed
    if config.behavior_data is not None:
        seeds["behavior_data_seed"] = config.behavior_data.seed
    if "seed" in config.intervention.parameters:
        seeds["intervention_seed"] = config.intervention.parameters["seed"]
    if config.training.enabled:
        seeds["training_seed"] = config.training.seed
    return seeds


def write_run_manifest(
    config: ExperimentConfig | SftConfig,
    output_dir: str | Path,
    *,
    data_fingerprints: dict[str, str] | None = None,
    artifacts: dict[str, str | None] | None = None,
    upload: dict[str, Any] | None = None,
    base_model: dict[str, Any] | None = None,
    archive: dict[str, Any] | None = None,
    replay_verification: dict[str, Any] | None = None,
    git_cwd: Path | None = None,
    method: Literal["ab", "bc"] | None = None,
) -> Path:
    """Write ``run_manifest.json`` into ``output_dir`` for an AB or BC run."""
    output = Path(output_dir).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    commit, dirty = detect_git_state(git_cwd)
    payload = {
        "schema_version": 2,
        "created_at": datetime.now(UTC).isoformat(),
        "name": config.name,
        "git_commit": commit,
        "git_dirty": dirty,
        "platform": platform.platform(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "base_model": (
            dict(base_model)
            if base_model is not None
            else {"id": config.model.id, "revision": config.model.revision}
        ),
        "seeds": extract_seeds(config),
        "data_fingerprints": data_fingerprints or {},
        "artifacts": artifacts or {},
        "upload": upload if upload is not None else {"status": "pending"},
    }
    if archive is not None:
        payload["archive"] = dict(archive)
    if replay_verification is not None:
        payload["replay_verification"] = dict(replay_verification)
    if isinstance(config, ExperimentConfig):
        payload["condition"] = config.sequence
        payload["experiment"] = config.to_dict()
    else:
        payload["condition"] = config.condition
        payload["config"] = config.to_dict()
    if method is not None:
        payload["method"] = method
    target = output / "run_manifest.json"
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def update_run_manifest(
    output_dir: str | Path,
    *,
    data_fingerprints: dict[str, str] | None = None,
    artifacts: dict[str, str | None] | None = None,
    upload: dict[str, Any] | None = None,
    base_model: dict[str, Any] | None = None,
    archive: dict[str, Any] | None = None,
    replay_verification: dict[str, Any] | None = None,
) -> Path | None:
    """Update an existing ``run_manifest.json`` in ``output_dir`` if present."""
    target = Path(output_dir).expanduser() / "run_manifest.json"
    if not target.is_file():
        return None
    payload = json.loads(target.read_text(encoding="utf-8"))
    if data_fingerprints is not None:
        merged_fp = dict(payload.get("data_fingerprints", {}))
        merged_fp.update(data_fingerprints)
        payload["data_fingerprints"] = merged_fp
    if artifacts is not None:
        merged_artifacts = dict(payload.get("artifacts", {}))
        merged_artifacts.update(artifacts)
        payload["artifacts"] = merged_artifacts
    if upload is not None:
        payload["upload"] = dict(upload)
    if base_model is not None:
        payload["base_model"] = dict(base_model)
    if archive is not None:
        payload["archive"] = dict(archive)
    if replay_verification is not None:
        payload["replay_verification"] = dict(replay_verification)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target
