"""Shared Brown Oscar CCV configuration, SSH ControlMaster, and ``interact`` runner.

Provides uniform Oscar execution primitives reused across ``cyber-steering eval``,
``cyber-steering train``, and any future GPU commands:
- ``OscarBaseConfig``: validated SLURM ``interact`` + remote path settings.
- ``start_control_master`` / ``close_control_master``: reuses an active user
  ``~/.ssh/config`` ControlMaster (skipping Duo 2FA) or opens a scoped temp socket.
- ``sync_to_oscar``: scoped ``rsync`` of code and configs over the same SSH socket.
- ``run_on_oscar``: runs any command on an interactive Oscar GPU node with live
  terminal streaming and clean GPU release on exit or Ctrl-C.
"""

from __future__ import annotations

import os
import pty
import re
import select
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

_STRICT_CONFIG = ConfigDict(extra="forbid", frozen=True)

NODE_SENTINEL_PREFIX = "__CYBER_STEERING_NODE__="
CMD_EXIT_SENTINEL_PREFIX = "__CYBER_STEERING_EXIT__="
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


class OscarBaseConfig(BaseModel):
    """Brown Oscar CCV interactive GPU node configuration (shared by --oscar commands)."""

    model_config = _STRICT_CONFIG

    host: str = Field(
        default="oscar",
        min_length=1,
        description="SSH host alias or user@ssh.ccv.brown.edu target.",
    )
    mode: Literal["interact"] = "interact"
    partition: str = Field(default="gpu", min_length=1)
    gpus: int = Field(default=1, ge=1)
    cpus: int = Field(default=4, ge=1)
    memory: str = Field(default="32g", min_length=1)
    walltime: str = Field(default="02:00:00", min_length=1)
    feature: str | None = Field(
        default=None,
        description="Optional Oscar interact -f node feature (e.g. 'a5000|geforce3090').",
    )
    remote_project_dir: str = Field(default="~/arrow-ai-csci2470", min_length=1)
    remote_data_dir: str = Field(default="~/scratch/arrow-ai-csci2470-data", min_length=1)
    remote_venv: str = Field(default="~/arrow-ai-csci2470/.venv", min_length=1)
    module_loads: list[str] = Field(default_factory=lambda: ["cuda"])
    startup_timeout_s: int = Field(default=900, ge=10)


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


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


def build_compute_node_prelude(cfg: OscarBaseConfig) -> list[str]:
    """Build shell setup lines executed once an interactive Oscar GPU node starts."""
    hf_cache = f"{cfg.remote_data_dir.rstrip('/')}/hf_cache"
    lines = [
        f'echo "{NODE_SENTINEL_PREFIX}$(hostname -f)"',
        f"export HF_HOME={hf_cache}",
        f"export TRANSFORMERS_CACHE={hf_cache}",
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
    echo: bool = True,
    _run: Callable[..., Any] = subprocess.run,
) -> Path | None:
    """Reuse an active user SSH ControlMaster or open a temporary one with live Duo prompt."""
    check = _run(
        ["ssh", "-O", "check", host],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if check.returncode == 0:
        if echo:
            print(
                f"[oscar] Reusing existing SSH connection to {host} (skipping Duo prompt).",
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
            f"[oscar] Connecting to {host} (approve SSH password / Duo 2FA prompt below)...",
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


def build_rsync_command(
    cfg: OscarBaseConfig,
    *,
    local_root: Path,
    sock_path: Path | None = None,
) -> list[str]:
    """Build a scoped ``rsync`` command to sync code and configs to ``remote_project_dir``."""
    candidates = ("src", "pyproject.toml", "configs")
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
    ]
    if sock_path is not None:
        cmd.extend(["-e", f"ssh -S {shlex.quote(str(sock_path))}"])
    dest = f"{cfg.host}:{cfg.remote_project_dir.rstrip('/')}/"
    cmd.extend([*sources, dest])
    return cmd


def sync_to_oscar(
    cfg: OscarBaseConfig,
    *,
    local_root: Path,
    sock_path: Path | None = None,
    echo: bool = True,
) -> None:
    """Sync local ``src/``, ``pyproject.toml``, and ``configs/`` to Oscar via ``rsync``."""
    ssh_ctl = ["ssh", "-S", str(sock_path)] if sock_path else ["ssh"]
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
    rsync_cmd = build_rsync_command(cfg, local_root=local_root, sock_path=sock_path)
    if echo:
        print(
            f"[oscar] Syncing code and configs to {cfg.host}:{cfg.remote_project_dir} ...",
            flush=True,
        )
    res = subprocess.run(rsync_cmd, cwd=local_root, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"rsync to {cfg.host} failed with exit code {res.returncode}.")


def run_on_oscar(
    cfg: OscarBaseConfig,
    remote_cmd: str,
    *,
    log_path: Path | None = None,
    echo: bool = True,
    sync: bool = True,
    local_root: Path | None = None,
) -> int:
    """Run ``remote_cmd`` on an Oscar interactive GPU node and stream progress live."""
    sock_path = start_control_master(cfg.host, echo=echo)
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
            print(f"[oscar] Requesting GPU via: {interact_cmd}", flush=True)

        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_fh = log_path.open("w", encoding="utf-8")

        ssh_ctl = ["ssh", "-S", str(sock_path)] if sock_path else ["ssh"]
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
                "\n[oscar] Interrupted — sending Ctrl-C and releasing Oscar GPU allocation...",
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
        close_control_master(cfg.host, sock_path)
