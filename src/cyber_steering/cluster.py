"""Resolve the shared YAML's remote paths for a selected Slurm cluster."""

from __future__ import annotations

import subprocess
from pathlib import PurePosixPath
from typing import TypeVar

from cyber_steering.oscar import OscarBaseConfig

ConfigT = TypeVar("ConfigT", bound=OscarBaseConfig)


def _suffix(path: str, marker: str) -> str:
    """Keep the YAML path below its home or scratch root."""
    if path.startswith(marker):
        return path[len(marker) :].strip("/")
    if marker in path:
        return path.split(marker, 1)[1].strip("/")
    return PurePosixPath(path).name


def _sherlock_user(host: str) -> str:
    """Read the SSH alias locally; this does not connect to the cluster."""
    result = subprocess.run(["ssh", "-G", host], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Cannot read SSH configuration for {host}: {result.stderr.strip()}")
    for line in result.stdout.splitlines():
        key, _, value = line.partition(" ")
        if key == "user" and value.strip():
            return value.strip()
    raise RuntimeError("SSH alias sherlock must specify a user.")


def resolve_cluster_config(
    cfg: ConfigT,
    cluster: str,
    *,
    mode_explicit: bool = False,
    host: str = "sherlock",
    partition: str | None = None,
) -> ConfigT:
    """Apply cluster roots while preserving directory names from the shared YAML."""
    if cluster == "oscar":
        return cfg
    if cluster != "sherlock":
        raise ValueError(f"Unknown cluster: {cluster}")
    if mode_explicit and cfg.mode == "interact":
        raise ValueError("Sherlock does not support interact mode; use sbatch.")
    user = _sherlock_user(host)
    project = f"/home/users/{user}/{_suffix(cfg.remote_project_dir, '~/')}"
    data = f"/scratch/users/{user}/{_suffix(cfg.remote_data_dir, '/scratch/')}"
    old_project = cfg.remote_project_dir.rstrip("/")
    venv = cfg.remote_venv
    if venv == old_project or venv.startswith(old_project + "/"):
        venv = project + venv[len(old_project) :]
    return type(cfg).model_validate(
        {
            **cfg.model_dump(mode="python"),
            "cluster": "sherlock",
            "host": host,
            "mode": "sbatch",
            "partition": partition or "willhies",
            "remote_project_dir": project,
            "remote_data_dir": data,
            "remote_venv": venv,
        }
    )


def resolve_model_id(model_id: str, source_data_dir: str, resolved_data_dir: str) -> str:
    """Move only project-managed model IDs to the selected data root."""
    marker = f"/{PurePosixPath(source_data_dir).name}/models/"
    if marker in model_id and model_id.startswith(("/", "~/")):
        return resolved_data_dir.rstrip("/") + "/models/" + model_id.split(marker, 1)[1]
    return model_id
