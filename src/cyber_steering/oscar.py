"""Shared Brown Oscar CCV configuration, SSH ControlMaster, ``interact``, and ``sbatch`` runner.

Provides uniform Oscar execution primitives reused across ``cyber-steering eval``,
``cyber-steering train``, and any future GPU commands:
- ``OscarBaseConfig``: validated SLURM ``interact`` / ``sbatch`` + remote path settings.
- ``start_control_master`` / ``close_control_master``: reuses an active user
  ``~/.ssh/config`` ControlMaster (skipping Duo 2FA) or opens a scoped temp socket.
- ``sync_to_oscar``: scoped ``rsync`` of code and configs over the same SSH socket.
- ``run_on_oscar``: dispatches to either live PTY ``interact`` or detached ``sbatch``
  with optional live log following (safe ``Ctrl-C`` detach without killing the job).
"""

from __future__ import annotations

import json
import os
import pty
import re
import select
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

_STRICT_CONFIG = ConfigDict(extra="forbid", frozen=True)

OscarMode = Literal["interact", "sbatch"]

NODE_SENTINEL_PREFIX = "__CYBER_STEERING_NODE__="
CMD_EXIT_SENTINEL_PREFIX = "__CYBER_STEERING_EXIT__="
DEFAULT_JOBS_PATH = Path.home() / ".cache" / "cyber-steering" / "oscar_jobs.json"
OSCAR_LOGS_LOCAL_DIR = Path("outputs") / "oscar-logs"
TERMINAL_SLURM_STATES = frozenset(
    {
        "COMPLETED",
        "FAILED",
        "OUT_OF_MEMORY",
        "TIMEOUT",
        "CANCELLED",
        "NODE_FAIL",
        "BOOT_FAIL",
        "PREEMPTED",
    }
)
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


class OscarBaseConfig(BaseModel):
    """Brown Oscar CCV GPU execution configuration (shared by --oscar commands)."""

    model_config = _STRICT_CONFIG

    cluster: Literal["oscar", "sherlock"] = "oscar"

    host: str = Field(
        default="oscar",
        min_length=1,
        description="SSH host alias or user@ssh.ccv.brown.edu target.",
    )
    mode: OscarMode = "interact"
    partition: str = Field(default="gpu", min_length=1)
    gpus: int = Field(default=1, ge=1)
    cpus: int = Field(default=4, ge=1)
    memory: str = Field(default="32g", min_length=1)
    walltime: str = Field(default="02:00:00", min_length=1)
    feature: str | None = Field(
        default=None,
        description="Optional Oscar GPU node feature / constraint (e.g. 'a5000|geforce3090').",
    )
    remote_project_dir: str = Field(default="~/arrow-ai-csci2470", min_length=1)
    remote_data_dir: str = Field(default="~/scratch/arrow-ai-csci2470-data", min_length=1)
    remote_venv: str = Field(default="~/arrow-ai-csci2470/.venv", min_length=1)
    module_loads: list[str] = Field(default_factory=lambda: ["cuda"])
    startup_timeout_s: int = Field(default=900, ge=10)


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


_BATCH_SSH: ContextVar[bool] = ContextVar("batch_ssh", default=False)


@contextmanager
def noninteractive_ssh():
    token = _BATCH_SSH.set(True)
    try:
        yield
    finally:
        _BATCH_SSH.reset(token)


def _ssh_ctl(sock_path: Path | None) -> list[str]:
    cmd = ["ssh"]
    if _BATCH_SSH.get():
        cmd.extend(["-o", "BatchMode=yes"])
    if sock_path is not None:
        cmd.extend(["-S", str(sock_path)])
    return cmd


def _rsync_ssh(sock_path: Path | None) -> str | None:
    if sock_path is None and not _BATCH_SSH.get():
        return None
    return shlex.join(_ssh_ctl(sock_path))


def control_master_alive(host: str, sock_path: Path | None) -> bool:
    cmd = ["ssh"]
    if sock_path is not None:
        cmd.extend(["-S", str(sock_path)])
    return subprocess.run(
        [*cmd, "-O", "check", host], check=False,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ).returncode == 0


def build_interact_command(cfg: OscarBaseConfig) -> str:
    """Build Brown Oscar CCV ``interact`` invocation for an interactive GPU node."""
    parts = [
        "interact",
        "-q",
        cfg.partition,
        "-g",
        str(cfg.gpus),
        "-n",
        str(cfg.cpus),
        "-m",
        cfg.memory,
        "-t",
        cfg.walltime,
    ]
    if cfg.feature:
        parts.extend(["-f", shlex.quote(cfg.feature)])
    return " ".join(parts)


def build_hf_cache_env_lines(remote_data_dir: str) -> list[str]:
    """Pin Hugging Face cache variables under ``remote_data_dir/hf_cache``.

    Cluster environments (e.g. Sherlock) may pre-export ``HF_HUB_CACHE`` or
    ``HUGGINGFACE_HUB_CACHE``, which otherwise override ``HF_HOME``.
    """
    hf_cache = f"{remote_data_dir.rstrip('/')}/hf_cache"
    hub_cache = f"{hf_cache}/hub"
    return [
        f"export HF_HOME={hf_cache}",
        f"export HF_HUB_CACHE={hub_cache}",
        f"export HUGGINGFACE_HUB_CACHE={hub_cache}",
        f"export TRANSFORMERS_CACHE={hub_cache}",
        f"export HF_DATASETS_CACHE={hf_cache}/datasets",
        f"export HF_XET_CACHE={hf_cache}/xet",
        f"export HF_ASSETS_CACHE={hf_cache}/assets",
        f"export HUGGINGFACE_ASSETS_CACHE={hf_cache}/assets",
        f"export HF_MODULES_CACHE={hf_cache}/modules",
    ]


def build_compute_node_prelude(cfg: OscarBaseConfig) -> list[str]:
    """Build shell setup lines executed once an interactive Oscar GPU node starts."""
    lines = [
        f'echo "{NODE_SENTINEL_PREFIX}$(hostname -f)"',
        *build_hf_cache_env_lines(cfg.remote_data_dir),
        f"cd {cfg.remote_project_dir}",
    ]
    for mod in cfg.module_loads:
        lines.append(f"module load {mod}")
    lines.append(f"source {cfg.remote_venv.rstrip('/')}/bin/activate")
    return lines


def build_remote_command_script(
    remote_cmd: str,
    cfg: OscarBaseConfig,
    *,
    exit_sentinel: str = CMD_EXIT_SENTINEL_PREFIX,
) -> str:
    """Build the full compute-node script that runs ``remote_cmd`` and reports its exit code."""
    lines = build_compute_node_prelude(cfg)
    lines.append(f'{remote_cmd}; echo "{exit_sentinel}$?"')
    return "\n".join(lines) + "\n"


def build_sbatch_script(
    remote_cmd: str,
    cfg: OscarBaseConfig,
    *,
    job_name: str,
) -> str:
    """Build a SLURM ``sbatch`` script for long-lived GPU execution on Oscar."""
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", job_name).strip("_") or "cyber-steering"
    lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={safe_name}",
        f"#SBATCH --partition={cfg.partition}",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        (
            f"#SBATCH --gpus={cfg.gpus}"
            if cfg.cluster == "sherlock"
            else f"#SBATCH --gres=gpu:{cfg.gpus}"
        ),
        f"#SBATCH --cpus-per-task={cfg.cpus}",
        f"#SBATCH --mem={cfg.memory}",
        f"#SBATCH --time={cfg.walltime}",
    ]
    if cfg.feature:
        lines.append(f"#SBATCH --constraint={cfg.feature}")
    lines.extend(
        [
            "",
            "set -euo pipefail",
            "export PYTHONUNBUFFERED=1",
            *build_hf_cache_env_lines(cfg.remote_data_dir),
            f"cd {cfg.remote_project_dir}",
        ]
    )
    for mod in cfg.module_loads:
        lines.append(f"module load {mod}")
    lines.extend(
        [
            f"source {cfg.remote_venv.rstrip('/')}/bin/activate",
            remote_cmd,
        ]
    )
    return "\n".join(lines) + "\n"


def parse_compute_node(text: str) -> str | None:
    """Extract the assigned Oscar compute node hostname from PTY output."""
    cleaned = strip_ansi(text)
    for line in cleaned.splitlines():
        if NODE_SENTINEL_PREFIX in line:
            candidate = line.split(NODE_SENTINEL_PREFIX, 1)[1].strip()
            if candidate and "$(" not in candidate and "hostname" not in candidate:
                return candidate.split()[0]
    return None


def parse_exit_code(text: str, prefix: str = CMD_EXIT_SENTINEL_PREFIX) -> int | None:
    """Extract an integer exit code emitted after ``prefix`` (ignoring echoed shell vars)."""
    cleaned = strip_ansi(text)
    for line in cleaned.splitlines():
        if prefix in line:
            parts = line.split(prefix, 1)[1].strip().split()
            if parts and parts[0].isdigit():
                return int(parts[0])
    return None


def start_control_master(
    host: str,
    *,
    cluster: str | None = None,
    echo: bool = True,
    _run: Callable[..., Any] = subprocess.run,
) -> Path | None:
    """Reuse an active user SSH ControlMaster or open a temporary one with live Duo prompt."""
    from cyber_steering.oscar_setup import require_ssh_alias

    label = cluster or ("sherlock" if host == "sherlock" else "oscar")
    require_ssh_alias(host)
    check = _run(
        ["ssh", "-O", "check", host],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if check.returncode == 0:
        if echo:
            print(
                f"[{label}] Reusing existing SSH connection to {host} (skipping Duo prompt).",
                flush=True,
            )
        return None

    tmp_dir = Path(tempfile.mkdtemp(prefix="cs_oscar_"))
    sock_path = tmp_dir / "ctrl.sock"
    cmd = [
        "ssh",
        "-M",
        "-S",
        str(sock_path),
        "-o",
        "ControlPersist=no",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=20",
        "-fN",
        host,
    ]
    if echo:
        print(
            f"[{label}] Connecting to {host} (approve SSH password / Duo 2FA prompt below)...",
            flush=True,
        )
    res = _run(cmd, check=False)
    if res.returncode != 0:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise RuntimeError(
            f"SSH ControlMaster login to '{host}' failed (exit code {res.returncode})."
        )
    return sock_path


def close_control_master(
    host: str,
    sock_path: Path | None,
    *,
    _run: Callable[..., Any] = subprocess.run,
) -> None:
    """Close a temporary ControlMaster socket. Never closes a reused user ControlMaster."""
    if sock_path is None:
        return
    _run(
        ["ssh", "-S", str(sock_path), "-O", "exit", host],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    sock_dir = sock_path.parent
    if sock_dir.name.startswith("cs_oscar_"):
        shutil.rmtree(sock_dir, ignore_errors=True)


def remote_shell_path(path: str) -> str:
    """Shell token for a remote path. A leading ``~`` stays unquoted so the shell expands it."""
    if path.startswith("~/"):
        rest = path[2:]
        return "~/" + (shlex.quote(rest) if rest else "")
    return shlex.quote(path)


def remote_double_quoted(path: str) -> str:
    """Double-quoted remote path, with a leading ``~`` rewritten to ``$HOME``."""
    if path.startswith("~/"):
        rest = path[2:].replace('"', '\\"')
        return f'"$HOME/{rest}"'
    return shlex.quote(path)


CODE_SYNC_DIRS: tuple[str, ...] = (
    "src",
    "configs",
    "scripts",
    "docker",
    "slurm",
    "tests",
    "manifests",
    "examples",
    "docs",
)
CODE_SYNC_FILES: tuple[str, ...] = (
    "pyproject.toml",
    "uv.lock",
    "README.md",
    "README_EVAL.md",
    "README_TRAIN.md",
)
ALL_CODE_SYNC_PATHS: tuple[str, ...] = (*CODE_SYNC_DIRS, *CODE_SYNC_FILES)


def build_rsync_command(
    cfg: OscarBaseConfig,
    *,
    local_root: Path,
    sock_path: Path | None = None,
    extra_paths: tuple[str, ...] = (),
    dry_run: bool = False,
) -> list[str]:
    """Build a scoped ``rsync`` command to sync code and configs to ``remote_project_dir``."""
    candidates = tuple(dict.fromkeys(("src", "pyproject.toml", "configs", *extra_paths)))
    sources = [name for name in candidates if (local_root / name).exists()]
    if not sources:
        raise FileNotFoundError(
            f"None of {candidates} found under {local_root}; cannot sync to Oscar."
        )
    cmd = [
        "rsync",
        "-azR",
        "--exclude",
        "__pycache__",
        "--exclude",
        "*.pyc",
        "--exclude",
        ".DS_Store",
        "--exclude",
        "*.egg-info",
    ]
    if dry_run:
        cmd.extend(["-n", "--itemize-changes"])
    transport = _rsync_ssh(sock_path)
    if transport is not None:
        cmd.extend(["-e", transport])
    dest = f"{cfg.host}:{cfg.remote_project_dir.rstrip('/')}/"
    cmd.extend([*sources, dest])
    return cmd


def sync_to_oscar(
    cfg: OscarBaseConfig,
    *,
    local_root: Path,
    sock_path: Path | None = None,
    echo: bool = True,
    extra_paths: tuple[str, ...] = (),
    dry_run: bool = False,
) -> None:
    """Sync local code and configs to the cluster via ``rsync``."""
    if not dry_run:
        ssh_ctl = _ssh_ctl(sock_path)
        mkdir_res = subprocess.run(
            [*ssh_ctl, cfg.host, f"mkdir -p {cfg.remote_project_dir}"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        if mkdir_res.returncode != 0:
            raise RuntimeError(
                f"Failed to prepare remote directory {cfg.remote_project_dir} on {cfg.host}: "
                f"{mkdir_res.stderr.strip()}"
            )
    rsync_cmd = build_rsync_command(
        cfg,
        local_root=local_root,
        sock_path=sock_path,
        extra_paths=extra_paths,
        dry_run=dry_run,
    )
    if echo:
        mode = " (dry-run)" if dry_run else ""
        print(
            f"[{cfg.cluster}] Syncing code and configs to {cfg.host}:{cfg.remote_project_dir}{mode} ...",
            flush=True,
        )
    res = subprocess.run(rsync_cmd, cwd=local_root, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"rsync to {cfg.host} failed with exit code {res.returncode}.")


def build_pull_code_rsync_command(
    cfg: OscarBaseConfig,
    *,
    local_root: Path,
    sock_path: Path | None = None,
    dry_run: bool = False,
) -> list[str]:
    """Build an ``rsync`` command that pulls only code/config files from ``remote_project_dir``."""
    cmd = [
        "rsync",
        "-az",
        "--exclude",
        "__pycache__/",
        "--exclude",
        "*.pyc",
        "--exclude",
        ".DS_Store",
        "--exclude",
        "*.egg-info/",
    ]
    for dirname in CODE_SYNC_DIRS:
        cmd.extend(["--include", f"/{dirname}/", "--include", f"/{dirname}/**"])
    for filename in CODE_SYNC_FILES:
        cmd.extend(["--include", f"/{filename}"])
    cmd.extend(["--exclude", "*"])
    if dry_run:
        cmd.extend(["-n", "--itemize-changes"])
    transport = _rsync_ssh(sock_path)
    if transport is not None:
        cmd.extend(["-e", transport])
    cmd.extend([f"{cfg.host}:{cfg.remote_project_dir.rstrip('/')}/", f"{local_root}/"])
    return cmd


def sync_code_to_cluster(
    cfg: OscarBaseConfig,
    *,
    local_root: Path,
    echo: bool = True,
    dry_run: bool = False,
) -> None:
    """Sync all local code and config files to the selected cluster."""
    sock_path = start_control_master(cfg.host, cluster=cfg.cluster, echo=echo)
    try:
        sync_to_oscar(
            cfg,
            local_root=local_root,
            sock_path=sock_path,
            echo=echo,
            extra_paths=ALL_CODE_SYNC_PATHS,
            dry_run=dry_run,
        )
    finally:
        close_control_master(cfg.host, sock_path)


def sync_code_and_logs_from_cluster(
    cfg: OscarBaseConfig,
    *,
    local_root: Path,
    echo: bool = True,
    dry_run: bool = False,
) -> None:
    """Sync all code files and SLURM logs from the selected cluster to ``local_root``."""
    sock_path = start_control_master(cfg.host, cluster=cfg.cluster, echo=echo)
    try:
        code_cmd = build_pull_code_rsync_command(
            cfg,
            local_root=local_root,
            sock_path=sock_path,
            dry_run=dry_run,
        )
        if echo:
            mode = " (dry-run)" if dry_run else ""
            print(
                f"[{cfg.cluster}] Pulling code files from "
                f"{cfg.host}:{cfg.remote_project_dir} to {local_root}{mode} ...",
                flush=True,
            )
        res = subprocess.run(code_cmd, cwd=local_root, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"rsync of code from {cfg.host} failed with exit code {res.returncode}."
            )

        remote_logs = f"{cfg.remote_data_dir.rstrip('/')}/logs"
        local_logs = (
            local_root / OSCAR_LOGS_LOCAL_DIR
            if cfg.host == "oscar"
            else local_root / OSCAR_LOGS_LOCAL_DIR / cfg.host
        )
        if echo:
            mode = " (dry-run)" if dry_run else ""
            print(
                f"[{cfg.cluster}] Pulling logs from "
                f"{cfg.host}:{remote_logs} to {local_logs}{mode} ...",
                flush=True,
            )
        ok = pull_from_oscar(
            cfg,
            remote_dir=remote_logs,
            local_dir=local_logs,
            sock_path=sock_path,
            echo=False,
            dry_run=dry_run,
        )
        if not ok and echo:
            print(
                f"[{cfg.cluster}] Logs not pulled (remote dir may not exist yet): {remote_logs}",
                flush=True,
            )
    finally:
        close_control_master(cfg.host, sock_path)


def load_oscar_jobs(jobs_path: Path | None = None) -> list[dict[str, Any]]:
    target = jobs_path or DEFAULT_JOBS_PATH
    if not target.exists():
        return []
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def record_oscar_job(entry: dict[str, Any], *, jobs_path: Path | None = None) -> None:
    target = jobs_path or DEFAULT_JOBS_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    jobs = load_oscar_jobs(target)
    jobs.append(entry)
    jobs = jobs[-50:]
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(jobs, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, target)


def resolve_oscar_job(
    job_id: str | None = None,
    *,
    host: str | None = None,
    jobs_path: Path | None = None,
) -> dict[str, Any] | None:
    jobs = [
        entry for entry in load_oscar_jobs(jobs_path)
        if host is None or str(entry.get("host") or "oscar") == host
    ]
    if not jobs:
        return None
    if job_id is None:
        return jobs[-1]
    for entry in reversed(jobs):
        if str(entry.get("job_id")) == str(job_id):
            return entry
    return None


def dedupe_oscar_jobs(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Latest cache entry per host and job id, oldest first.

    A repeated job id keeps the later record and is ordered by that later write,
    so the last item is the most recently recorded job.
    """
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in jobs:
        job_id = str(entry.get("job_id") or "")
        if job_id:
            latest[(str(entry.get("host") or "oscar"), job_id)] = entry
    seen: set[tuple[str, str]] = set()
    newest_first: list[dict[str, Any]] = []
    for entry in reversed(jobs):
        job_id = str(entry.get("job_id") or "")
        key = (str(entry.get("host") or "oscar"), job_id)
        if not job_id or key in seen:
            continue
        seen.add(key)
        newest_first.append(latest[key])
    newest_first.reverse()
    return newest_first


def remote_logs_dir(log_path: str) -> str | None:
    """Parent directory of a remote SLURM log path.

    ``~/scratch/.../logs/name-123.log`` stays unexpanded so rsync still sees ``~``.
    A bare filename has no directory and returns None.
    """
    text = log_path.strip()
    if not text:
        return None
    parent = str(Path(text).parent)
    if parent in ("", "."):
        return None
    return parent


def oscar_queue_states(
    host: str,
    *,
    sock_path: Path | None = None,
) -> dict[str, str]:
    """Map job id to SLURM state from one ``squeue --me``. Empty if the query fails."""
    res = subprocess.run(
        [*_ssh_ctl(sock_path), host, "squeue --me -h -o '%i %T'"],
        check=False,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return {}
    states: dict[str, str] = {}
    for line in res.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            states[parts[0]] = parts[1]
    return states


def lookup_remote_log_path(
    host: str,
    job_id: str,
    *,
    sock_path: Path | None = None,
) -> str | None:
    """Query ``scontrol show job`` for a job's ``StdOut`` log path."""
    res = subprocess.run(
        [*_ssh_ctl(sock_path), host, f"scontrol show job {shlex.quote(str(job_id))}"],
        check=False,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return None
    match = re.search(r"\bStdOut=(\S+)", res.stdout)
    return match.group(1) if match else None


def submit_sbatch_on_oscar(
    cfg: OscarBaseConfig,
    remote_cmd: str,
    *,
    job_name: str,
    sync: bool = True,
    local_root: Path | None = None,
    echo: bool = True,
    sock_path: Path | None = None,
    jobs_path: Path | None = None,
    job_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Sync code (optional) and submit ``remote_cmd`` via ``sbatch`` on Oscar."""
    if sync:
        sync_to_oscar(
            cfg,
            local_root=local_root or Path.cwd(),
            sock_path=sock_path,
            echo=echo,
        )

    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", job_name).strip("_") or "cyber-steering"
    script = build_sbatch_script(remote_cmd, cfg, job_name=safe_name)
    log_dir = f"{cfg.remote_data_dir.rstrip('/')}/logs"
    # ``--output=~/...`` is not a word-initial ``~``, so the shell would leave a
    # literal tilde directory. ``$HOME`` expands inside the double quotes.
    log_file = remote_double_quoted(f"{log_dir}/{safe_name}-%j.log")
    remote_submit = (
        f"mkdir -p {log_dir} && "
        f"sbatch --parsable "
        f"--output={log_file} "
        f"--error={log_file}"
    )
    res = subprocess.run(
        [*_ssh_ctl(sock_path), cfg.host, remote_submit],
        input=script,
        text=True,
        capture_output=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"sbatch submission on {cfg.host} failed (exit code {res.returncode}): "
            f"{res.stderr.strip()}"
        )

    raw_out = res.stdout.strip().splitlines()
    if not raw_out:
        raise RuntimeError(f"sbatch returned empty output on {cfg.host}.")
    job_id = raw_out[-1].split(";", 1)[0].strip()
    log_path = f"{log_dir}/{safe_name}-{job_id}.log"

    entry = {
        "job_id": job_id,
        "job_name": safe_name,
        "host": cfg.host,
        "cluster": cfg.cluster,
        "log_path": log_path,
        "submitted_at": time.time(),
    }
    for key, value in (job_meta or {}).items():
        if key not in entry and value is not None:
            entry[key] = value
    record_oscar_job(entry, jobs_path=jobs_path)
    if echo:
        print(f"[{cfg.cluster}] Submitted sbatch job {job_id} ({safe_name})", flush=True)
        print(f"[{cfg.cluster}] Remote log: {log_path}", flush=True)
    return entry


def get_oscar_job_state(
    host: str,
    job_id: str,
    *,
    sock_path: Path | None = None,
) -> tuple[str, str]:
    """Return ``(STATE, detail)`` for a SLURM job via ``squeue`` with ``sacct`` fallback."""
    ssh_ctl = _ssh_ctl(sock_path)
    quoted_id = shlex.quote(str(job_id))
    sq = subprocess.run(
        [*ssh_ctl, host, f"squeue -j {quoted_id} -h -o '%T|%R'"],
        check=False,
        capture_output=True,
        text=True,
    )
    if sq.returncode == 0 and sq.stdout.strip():
        line = sq.stdout.strip().splitlines()[0]
        state, _, detail = line.partition("|")
        return state.strip().split()[0], detail.strip()

    sa = subprocess.run(
        [
            *ssh_ctl,
            host,
            f"sacct -j {quoted_id} -n -X -o State,ExitCode --parsable2",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if sa.returncode == 0 and sa.stdout.strip():
        for raw in sa.stdout.strip().splitlines():
            parts = raw.strip().split("|")
            if parts and parts[0].strip():
                state = parts[0].strip().split()[0]
                detail = parts[1].strip() if len(parts) > 1 else ""
                return state, detail
    if _BATCH_SSH.get() and (sq.returncode != 0 or sa.returncode != 0):
        detail = sa.stderr.strip() or sq.stderr.strip() or "SSH command failed"
        raise RuntimeError(
            f"SSH connection to {host} failed while checking job {job_id}: {detail}"
        )
    return "UNKNOWN", ""


def follow_oscar_job(
    host: str,
    job_id: str,
    log_path: str,
    *,
    cluster: str | None = None,
    sock_path: Path | None = None,
    poll_interval_s: float = 3.0,
    echo: bool = True,
    detach_on_interrupt: bool = True,
    on_tick: Callable[[], None] | None = None,
    tick_interval_s: float = 30.0,
    on_log_line: Callable[[str], None] | None = None,
) -> int:
    """Wait for an ``sbatch`` job to start and stream its log live.

    Pressing ``Ctrl-C`` detaches locally without stopping or cancelling the Oscar job.
    Provisioning passes ``detach_on_interrupt=False`` so the caller can cancel the job.
    ``on_tick`` runs about every ``tick_interval_s`` while waiting or tailing. A tick
    that raises is reported and does not stop the log tail.
    When ``on_log_line`` is set, log lines go to that callback instead of the terminal
    so a Rich live view can show them.
    """
    label = cluster or ("sherlock" if host == "sherlock" else "oscar")
    ssh_ctl = _ssh_ctl(sock_path)
    if echo and detach_on_interrupt:
        print(
            f"[{label}] Following job {job_id} "
            f"(Ctrl-C detaches safely; job keeps running on {label.capitalize()}).",
            flush=True,
        )
        print(
            f"[{label}] Re-attach anytime: uv run cyber-steering --{label} cluster-logs {job_id}",
            flush=True,
        )
    elif echo:
        print(
            f"[{label}] Waiting for setup job {job_id} (Ctrl-C cancels it).",
            flush=True,
        )

    tail_proc: subprocess.Popen[bytes] | None = None
    reader: threading.Thread | None = None
    last_status: tuple[str, str] | None = None
    last_tick = time.monotonic()

    def deliver(line: str) -> None:
        if on_log_line is None:
            return
        try:
            on_log_line(line)
        except Exception:
            return

    def emit_saved_log() -> None:
        if on_log_line is not None:
            res = subprocess.run(
                [*ssh_ctl, host, f"cat {log_path} 2>/dev/null || true"],
                check=False,
                capture_output=True,
                text=True,
            )
            for line in res.stdout.splitlines():
                deliver(line)
        elif echo:
            subprocess.run(
                [*ssh_ctl, host, f"cat {log_path} 2>/dev/null || true"],
                check=False,
            )

    def stop_tail() -> None:
        nonlocal tail_proc
        if tail_proc is not None and tail_proc.poll() is None:
            tail_proc.terminate()
            try:
                tail_proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                tail_proc.kill()
        if reader is not None:
            reader.join(timeout=2.0)

    def maybe_tick() -> None:
        nonlocal last_tick
        if on_tick is None:
            return
        now = time.monotonic()
        if now - last_tick < tick_interval_s:
            return
        last_tick = now
        try:
            on_tick()
        except Exception as exc:
            if echo:
                print(f"[{label}] Result sync failed: {exc}", flush=True)

    try:
        try:
            while True:
                maybe_tick()
                state, detail = get_oscar_job_state(host, job_id, sock_path=sock_path)
                if (state, detail) != last_status:
                    last_status = (state, detail)
                    if echo:
                        suffix = f" ({detail})" if detail else ""
                        print(f"[{label}] Job {job_id}: {state}{suffix}", flush=True)
                if state in TERMINAL_SLURM_STATES:
                    emit_saved_log()
                    return 0 if state == "COMPLETED" else 1
                if state == "RUNNING":
                    break
                time.sleep(poll_interval_s)

            tail_proc = subprocess.Popen(
                [*ssh_ctl, host, f"tail -n +1 -F {log_path}"],
                stdout=subprocess.PIPE if on_log_line is not None else None,
                stderr=subprocess.STDOUT if on_log_line is not None else None,
            )
            if on_log_line is not None and tail_proc.stdout is not None:
                stream = tail_proc.stdout

                def _pump() -> None:
                    for raw in stream:
                        deliver(raw.decode("utf-8", errors="replace").rstrip("\r\n"))

                reader = threading.Thread(target=_pump, name="oscar-log-tail", daemon=True)
                reader.start()
            while True:
                maybe_tick()
                if tail_proc.poll() is not None:
                    state, _ = get_oscar_job_state(host, job_id, sock_path=sock_path)
                    return 0 if state == "COMPLETED" else 1
                state, detail = get_oscar_job_state(host, job_id, sock_path=sock_path)
                if state in TERMINAL_SLURM_STATES:
                    time.sleep(min(0.5, poll_interval_s))
                    if echo:
                        suffix = f" ({detail})" if detail else ""
                        print(
                            f"\n[{label}] Job {job_id} finished: {state}{suffix}",
                            flush=True,
                        )
                    return 0 if state == "COMPLETED" else 1
                time.sleep(poll_interval_s)
        except KeyboardInterrupt:
            if not detach_on_interrupt:
                raise
            if echo:
                print(
                    f"\n[{label}] Detached from job {job_id} "
                    f"(still running on {label.capitalize()}).\n"
                    f"  Re-attach: uv run cyber-steering --{label} cluster-logs {job_id}\n"
                    f"  Cancel:    uv run cyber-steering --{label} cluster-cancel {job_id}",
                    flush=True,
                )
            return 0
    finally:
        stop_tail()


def oscar_job_status(host: str = "oscar", *, echo: bool = True) -> str:
    """Return active SLURM jobs for the current user on Oscar."""
    sock_path = start_control_master(host, echo=echo)
    try:
        res = subprocess.run(
            [
                *_ssh_ctl(sock_path),
                host,
                "squeue --me -o '%.12i %.24j %.10T %.10M %.10l %.20R'",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"squeue failed on {host}: {res.stderr.strip()}")
        return res.stdout
    finally:
        close_control_master(host, sock_path)


def cancel_oscar_job(host: str, job_id: str, *, echo: bool = True) -> None:
    """Cancel a SLURM job on Oscar via ``scancel``."""
    sock_path = start_control_master(host, echo=echo)
    try:
        res = subprocess.run(
            [*_ssh_ctl(sock_path), host, f"scancel {shlex.quote(str(job_id))}"],
            check=False,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"scancel {job_id} failed on {host}: {res.stderr.strip()}")
    finally:
        close_control_master(host, sock_path)


def _run_interact_on_oscar(
    cfg: OscarBaseConfig,
    remote_cmd: str,
    *,
    sock_path: Path | None,
    log_path: Path | None = None,
    echo: bool = True,
    sync: bool = True,
    local_root: Path | None = None,
) -> int:
    master_fd: int | None = None
    proc: subprocess.Popen[bytes] | None = None
    log_fh = None
    try:
        if sync:
            sync_to_oscar(
                cfg,
                local_root=local_root or Path.cwd(),
                sock_path=sock_path,
                echo=echo,
            )

        interact_cmd = build_interact_command(cfg)
        remote_script = build_remote_command_script(remote_cmd, cfg)
        if echo:
            print(f"[{cfg.cluster}] Requesting GPU via: {interact_cmd}", flush=True)

        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_fh = log_path.open("w", encoding="utf-8")

        ssh_ctl = _ssh_ctl(sock_path)
        master_fd, slave_fd = pty.openpty()
        try:
            proc = subprocess.Popen(
                [*ssh_ctl, "-tt", cfg.host],
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                close_fds=True,
            )
        finally:
            try:
                os.close(slave_fd)
            except OSError:
                pass

        os.write(master_fd, (interact_cmd + "\n" + remote_script).encode("utf-8"))

        line_buf = ""
        exit_code: int | None = None
        while True:
            rlist, _, _ = select.select([master_fd], [], [], 0.25)
            if not rlist:
                if proc.poll() is not None:
                    break
                continue
            try:
                chunk = os.read(master_fd, 4096)
            except OSError:
                break
            if not chunk:
                break
            text = chunk.decode("utf-8", errors="replace")
            if echo:
                sys.stdout.write(text)
                sys.stdout.flush()
            line_buf += text
            while "\n" in line_buf:
                raw_line, line_buf = line_buf.split("\n", 1)
                clean = strip_ansi(raw_line).replace("\r", "").strip()
                if log_fh is not None and clean:
                    log_fh.write(clean + "\n")
                    log_fh.flush()
                if exit_code is None:
                    parsed = parse_exit_code(clean)
                    if parsed is not None:
                        exit_code = parsed
                        try:
                            os.write(master_fd, b"exit\nexit\n")
                        except OSError:
                            pass
            if exit_code is not None and proc.poll() is not None:
                break

        if exit_code is None and line_buf:
            clean_tail = strip_ansi(line_buf).replace("\r", "").strip()
            if log_fh is not None and clean_tail:
                log_fh.write(clean_tail + "\n")
                log_fh.flush()
            exit_code = parse_exit_code(clean_tail)

        if proc.poll() is None:
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
        return exit_code if exit_code is not None else (proc.returncode or 1)
    except KeyboardInterrupt:
        if echo:
            print(
                f"\n[{cfg.cluster}] Interrupted — sending Ctrl-C and releasing GPU allocation...",
                flush=True,
            )
        if master_fd is not None:
            try:
                os.write(master_fd, b"\x03\nexit\nexit\n")
            except OSError:
                pass
        return 130
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
        if master_fd is not None:
            try:
                os.close(master_fd)
            except OSError:
                pass
        if log_fh is not None:
            log_fh.close()


def pull_from_oscar(
    cfg: OscarBaseConfig,
    *,
    remote_dir: str,
    local_dir: Path,
    sock_path: Path | None = None,
    echo: bool = True,
    dry_run: bool = False,
) -> bool:
    """Copy a remote directory to ``local_dir``.

    A missing remote dir is a warning, not an error. Returns False when rsync fails.
    """
    if not dry_run:
        local_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["rsync", "-az"]
    if dry_run:
        cmd.extend(["-n", "--itemize-changes"])
    transport = _rsync_ssh(sock_path)
    if transport is not None:
        cmd.extend(["-e", transport])
    cmd.extend([f"{cfg.host}:{remote_dir.rstrip('/')}/", f"{local_dir}/"])
    if echo:
        print(f"[{cfg.cluster}] Pulling results to {local_dir}", flush=True)
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        if echo:
            print(
                f"[{cfg.cluster}] Results not pulled (remote dir may not exist yet): {remote_dir}",
                flush=True,
            )
        return False
    return True


def pull_oscar_logs_dir(
    cfg: OscarBaseConfig,
    *,
    remote_dir: str,
    local_dir: Path | None = None,
    sock_path: Path | None = None,
    echo: bool = True,
) -> None:
    """Copy one remote SLURM logs directory into ``outputs/oscar-logs``.

    Raises ``RuntimeError`` when rsync fails so the caller can report it and keep going.
    """
    destination = OSCAR_LOGS_LOCAL_DIR if local_dir is None else local_dir
    if echo:
        print(f"[{cfg.cluster}] Pulling logs to {destination}", flush=True)
    ok = pull_from_oscar(
        cfg,
        remote_dir=remote_dir,
        local_dir=destination,
        sock_path=sock_path,
        echo=False,
    )
    if not ok:
        raise RuntimeError(f"Logs not pulled (remote dir may not exist yet): {remote_dir}")


_OWN_CONNECTION = object()


def run_on_oscar(
    cfg: OscarBaseConfig,
    remote_cmd: str,
    *,
    job_name: str = "cyber-steering",
    follow: bool = True,
    log_path: Path | None = None,
    echo: bool = True,
    sync: bool = True,
    local_root: Path | None = None,
    before_run: Callable[[Path | None], None] | None = None,
    extra_paths: tuple[str, ...] = (),
    after_finish: Callable[[Path | None], None] | None = None,
    job_meta: dict[str, Any] | None = None,
    connection: Path | None | object = _OWN_CONNECTION,
) -> int:
    """Run ``remote_cmd`` on Oscar via ``sbatch`` (submit-and-follow) or live ``interact``."""
    owns_connection = connection is _OWN_CONNECTION
    sock_path = (
        start_control_master(cfg.host, cluster=cfg.cluster, echo=echo)
        if owns_connection else connection
    )
    try:
        if sync:
            stage_start = time.perf_counter()
            sync_to_oscar(
                cfg,
                local_root=local_root or Path.cwd(),
                sock_path=sock_path,
                echo=echo,
                extra_paths=extra_paths,
            )
            if _BATCH_SSH.get():
                print(f"[{cfg.cluster}] Sync: {time.perf_counter() - stage_start:.1f}s", flush=True)
        if before_run is not None:
            stage_start = time.perf_counter()
            before_run(sock_path)
            if _BATCH_SSH.get():
                print(f"[{cfg.cluster}] Environment preparation: {time.perf_counter() - stage_start:.1f}s", flush=True)
        if cfg.mode == "sbatch":
            stage_start = time.perf_counter()
            entry = submit_sbatch_on_oscar(
                cfg,
                remote_cmd,
                job_name=job_name,
                sync=False,
                local_root=local_root,
                echo=echo,
                sock_path=sock_path,
                job_meta=job_meta,
            )
            if _BATCH_SSH.get():
                print(f"[{cfg.cluster}] sbatch submission: {time.perf_counter() - stage_start:.1f}s", flush=True)
            if not follow:
                if echo:
                    job_id = entry["job_id"]
                    print(
                        f"  Follow logs: uv run cyber-steering --{cfg.cluster} "
                        f"cluster-logs {job_id}\n"
                        f"  Cancel job:  uv run cyber-steering --{cfg.cluster} "
                        f"cluster-cancel {job_id}",
                        flush=True,
                    )
                rc = 0
            else:
                rc = follow_oscar_job(
                    cfg.host,
                    str(entry["job_id"]),
                    str(entry["log_path"]),
                    cluster=cfg.cluster,
                    sock_path=sock_path,
                    echo=echo,
                )
        else:
            rc = _run_interact_on_oscar(
                cfg,
                remote_cmd,
                sock_path=sock_path,
                log_path=log_path,
                echo=echo,
                sync=False,
                local_root=local_root,
            )
        if after_finish is not None:
            after_finish(sock_path)
        return rc
    finally:
        if owns_connection:
            close_control_master(cfg.host, sock_path)
