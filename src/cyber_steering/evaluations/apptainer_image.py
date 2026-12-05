"""Build the Oscar Apptainer SIF for the RedCode eval sandbox.

The GPU eval job does not build the image. A short CPU batch job converts a
``docker save`` archive into ``<remote_data_dir>/arrow-redcode-eval.sif``.
"""

from __future__ import annotations

import shlex
import subprocess
import tempfile
import time
from pathlib import Path

from cyber_steering.evaluations.sandbox import default_apptainer_sif, image_exists
from cyber_steering.oscar import (
    OscarBaseConfig,
    _ssh_ctl,
    close_control_master,
    follow_oscar_job,
    record_oscar_job,
    remote_double_quoted,
    remote_shell_path,
    start_control_master,
)


def build_apptainer_sbatch_script(*, tar_path: str, sif_path: str) -> str:
    """CPU-batch script that converts a docker archive into a SIF. No GPU request."""
    tar = remote_double_quoted(tar_path)
    sif = remote_double_quoted(sif_path)
    lines = [
        "#!/usr/bin/env bash",
        "#SBATCH --job-name=eval-apptainer-sif",
        "#SBATCH --partition=batch",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        "#SBATCH --cpus-per-task=4",
        "#SBATCH --mem=16G",
        "#SBATCH --time=01:00:00",
        "",
        "set -euo pipefail",
        "module load apptainer || true",
        f"TAR={tar}",
        f"SIF={sif}",
        'mkdir -p "$(dirname "$SIF")"',
        'apptainer build --force "$SIF" "docker-archive://${TAR}"',
    ]
    return "\n".join(lines) + "\n"


def remote_nonempty_file(
    cfg: OscarBaseConfig,
    path: str,
    *,
    sock_path: Path | None,
) -> bool:
    """Return True when ``path`` exists on Oscar and is non-empty."""
    res = subprocess.run(
        [*_ssh_ctl(sock_path), cfg.host, f"test -s {remote_double_quoted(path)}"],
        check=False,
        capture_output=True,
        text=True,
    )
    return res.returncode == 0


def _submit_cpu_sbatch(
    cfg: OscarBaseConfig,
    script: str,
    *,
    sock_path: Path | None,
    echo: bool,
) -> tuple[str, str]:
    log_dir = f"{cfg.remote_data_dir.rstrip('/')}/logs"
    remote_submit = (
        f"mkdir -p {remote_shell_path(log_dir)} && "
        "sbatch --parsable "
        f"--output={remote_shell_path(log_dir)}/eval-apptainer-sif-%j.log "
        f"--error={remote_shell_path(log_dir)}/eval-apptainer-sif-%j.log"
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
    log_path = f"{log_dir}/eval-apptainer-sif-{job_id}.log"
    record_oscar_job(
        {
            "job_id": job_id,
            "job_name": "eval-apptainer-sif",
            "host": cfg.host,
            "log_path": log_path,
            "submitted_at": time.time(),
        }
    )
    if echo:
        print(f"[oscar] Submitted SIF build job {job_id}", flush=True)
        print(f"[oscar] Remote log: {log_path}", flush=True)
    return job_id, log_path


def ensure_apptainer_image(
    cfg: OscarBaseConfig,
    *,
    tag: str = "arrow-redcode-eval:latest",
    sock_path: Path | None = None,
    echo: bool = True,
) -> str:
    """Return the remote SIF path, building it on a CPU node when it is missing."""
    sif_path = default_apptainer_sif(cfg.remote_data_dir)
    owns_sock = sock_path is None
    if owns_sock:
        sock_path = start_control_master(cfg.host, echo=echo)
    tar_dir: Path | None = None
    try:
        if remote_nonempty_file(cfg, sif_path, sock_path=sock_path):
            if echo:
                print(f"[oscar] Apptainer image already present: {sif_path}", flush=True)
            return sif_path
        if not image_exists(tag):
            raise RuntimeError(
                f"Docker image '{tag}' was not found locally, and {sif_path} is missing "
                "on Oscar. Run `uv run cyber-steering eval-build-image` first."
            )
        tar_dir = Path(tempfile.mkdtemp(prefix="cs-apptainer-"))
        tar_local = tar_dir / "arrow-redcode-eval.tar"
        remote_tar = f"{cfg.remote_data_dir.rstrip('/')}/arrow-redcode-eval.tar"
        if echo:
            print(f"[oscar] Saving Docker image {tag} for Apptainer conversion...", flush=True)
        saved = subprocess.run(
            ["docker", "save", "-o", str(tar_local), tag],
            check=False,
        )
        if saved.returncode != 0:
            raise RuntimeError(f"docker save {tag} failed with exit code {saved.returncode}.")
        mkdir = subprocess.run(
            [
                *_ssh_ctl(sock_path),
                cfg.host,
                f"mkdir -p {remote_shell_path(cfg.remote_data_dir)}",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if mkdir.returncode != 0:
            raise RuntimeError(
                f"Failed to prepare {cfg.remote_data_dir} on {cfg.host}: {mkdir.stderr.strip()}"
            )
        rsync_cmd = ["rsync", "-az"]
        if sock_path is not None:
            rsync_cmd.extend(["-e", f"ssh -S {shlex.quote(str(sock_path))}"])
        rsync_cmd.extend([str(tar_local), f"{cfg.host}:{remote_tar}"])
        if echo:
            print(f"[oscar] Uploading image archive to {remote_tar}", flush=True)
        uploaded = subprocess.run(rsync_cmd, check=False)
        if uploaded.returncode != 0:
            raise RuntimeError(f"rsync of the Docker archive to {cfg.host} failed.")
        script = build_apptainer_sbatch_script(tar_path=remote_tar, sif_path=sif_path)
        job_id, log_path = _submit_cpu_sbatch(cfg, script, sock_path=sock_path, echo=echo)
        follow_oscar_job(
            cfg.host,
            job_id,
            log_path,
            sock_path=sock_path,
            echo=echo,
            detach_on_interrupt=False,
        )
        if not remote_nonempty_file(cfg, sif_path, sock_path=sock_path):
            raise RuntimeError(
                f"Apptainer image was not created at {sif_path}. "
                f"Inspect the build with `uv run cyber-steering oscar-logs {job_id}`."
            )
        if echo:
            print(f"[oscar] Apptainer image ready: {sif_path}", flush=True)
        return sif_path
    finally:
        if tar_dir is not None:
            for child in tar_dir.iterdir():
                child.unlink(missing_ok=True)
            tar_dir.rmdir()
        if owns_sock:
            close_control_master(cfg.host, sock_path)
