"""Build the Oscar Apptainer SIF for the RedCode eval sandbox.

The GPU eval job does not build the image. A short CPU batch job converts a
``docker save`` archive into ``<remote_data_dir>/arrow-redcode-eval.sif``.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import tempfile
import time
from pathlib import Path

from cyber_steering.evaluations.sandbox import (
    default_apptainer_sif,
    docker_platform_for_machine,
    image_exists,
    require_local_image_platform,
    sandbox_image_rebuild_command,
)
from cyber_steering.oscar import (
    OscarBaseConfig,
    _ssh_ctl,
    _rsync_ssh,
    close_control_master,
    follow_oscar_job,
    record_oscar_job,
    remote_double_quoted,
    remote_shell_path,
    start_control_master,
)


def build_apptainer_sbatch_script(*, tar_path: str, sif_path: str, partition: str = "batch") -> str:
    """CPU-batch script that converts a docker archive into a SIF. No GPU request."""
    tar = remote_double_quoted(tar_path)
    sif = remote_double_quoted(sif_path)
    lines = [
        "#!/usr/bin/env bash",
        "#SBATCH --job-name=eval-apptainer-sif",
        f"#SBATCH --partition={partition}",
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


def remote_uname_machine(host: str, *, sock_path: Path | None = None) -> str:
    """Run ``uname -m`` on ``host`` and return the machine string."""
    res = subprocess.run(
        [*_ssh_ctl(sock_path), host, "uname -m"],
        check=False,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        detail = res.stderr.strip() or res.stdout.strip()
        raise RuntimeError(f"uname -m on {host} failed: {detail}")
    machine = res.stdout.strip()
    if not machine:
        raise RuntimeError(f"uname -m on {host} returned no architecture.")
    return machine


_INSPECT_ARCH_LABELS = (
    "org.opencontainers.image.architecture",
    "org.label-schema.build-arch",
)
_SIF_LIST_MARK = "__SIF_LIST__"


def architecture_from_inspect_json(payload: str) -> str | None:
    """Read an architecture label from ``apptainer inspect --json`` output."""
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return None
    attributes = data.get("data", {}) if isinstance(data, dict) else {}
    if isinstance(attributes, dict):
        attributes = attributes.get("attributes", {})
    labels = attributes.get("labels", {}) if isinstance(attributes, dict) else {}
    if not isinstance(labels, dict):
        return None
    for key in _INSPECT_ARCH_LABELS:
        value = labels.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _descriptor_arch(item: object) -> str | None:
    if not isinstance(item, dict):
        return None
    for key in ("arch", "architecture"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    for key in ("metadata", "partition"):
        found = _descriptor_arch(item.get(key))
        if found:
            return found
    return None


def architecture_from_sif_list_json(payload: str) -> str | None:
    """Read the system-partition architecture from ``apptainer sif list --json``."""
    text = payload.strip()
    if not text:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    items: list[object]
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        items = []
        for key in ("descriptors", "data"):
            value = data.get(key)
            if isinstance(value, list):
                items = value
                break
    else:
        return None
    found: list[tuple[bool, str]] = []
    for item in items:
        arch = _descriptor_arch(item)
        if not arch:
            continue
        part = str(item.get("parttype", "")).lower() if isinstance(item, dict) else ""
        found.append(("system" in part, arch))
    for is_system, arch in found:
        if is_system:
            return arch
    return found[0][1] if found else None


def architecture_from_sif_report(payload: str) -> str | None:
    """Partition architecture from ``sif list`` JSON or its text table."""
    arch = architecture_from_sif_list_json(payload)
    if arch:
        return arch
    match = re.search(r"Squashfs/([A-Za-z0-9_]+)", payload)
    return match.group(1) if match else None


def container_architecture(inspect_text: str, sif_list_text: str = "") -> str:
    """Architecture Apptainer stored for the rootfs.

    ``org.label-schema.build-arch`` is the machine that ran ``apptainer build``.
    A foreign OCI image keeps its own ELF architecture in the SIF partition, so
    that value wins when ``sif list`` reports it.
    """
    partition = architecture_from_sif_report(sif_list_text)
    if partition:
        return partition
    label = architecture_from_inspect_json(inspect_text)
    if label:
        return label
    raise RuntimeError(
        "Could not read the Apptainer image architecture from `apptainer inspect --json`."
    )


def remote_sif_architecture(
    cfg: OscarBaseConfig,
    sif_path: str,
    *,
    sock_path: Path | None,
) -> str:
    """Return the architecture of ``sif_path`` on Oscar."""
    quoted = remote_double_quoted(sif_path)
    remote = (
        "module load apptainer || true; "
        f"apptainer inspect --json {quoted} && "
        f"echo {_SIF_LIST_MARK} && "
        f"(apptainer sif list --json {quoted} || apptainer sif list {quoted}) 2>/dev/null || true"
    )
    res = subprocess.run(
        [*_ssh_ctl(sock_path), cfg.host, remote],
        check=False,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        detail = res.stderr.strip() or res.stdout.strip()
        raise RuntimeError(f"apptainer inspect --json {sif_path} on {cfg.host} failed: {detail}")
    inspect_text, mark, list_text = res.stdout.partition(f"\n{_SIF_LIST_MARK}\n")
    if not mark:
        inspect_text = res.stdout
        list_text = ""
    return container_architecture(inspect_text, list_text)


def _require_sif_platform(
    cfg: OscarBaseConfig,
    sif_path: str,
    expected: str,
    *,
    sock_path: Path | None,
) -> None:
    """Raise when an existing SIF cannot run on Oscar."""
    try:
        actual = docker_platform_for_machine(
            remote_sif_architecture(cfg, sif_path, sock_path=sock_path)
        )
    except ValueError as exc:
        raise RuntimeError(
            f"Apptainer image {sif_path} reported an unsupported architecture ({exc}). "
            f"Delete {sif_path} and rebuild with `{sandbox_image_rebuild_command(cfg.cluster)}`."
        ) from exc
    if actual != expected:
        raise RuntimeError(
            f"Apptainer image {sif_path} is {actual}; {cfg.cluster} needs {expected}. "
            f"Delete {sif_path} and rebuild with `{sandbox_image_rebuild_command(cfg.cluster)}`."
        )


def _submit_cpu_sbatch(
    cfg: OscarBaseConfig,
    script: str,
    *,
    sock_path: Path | None,
    echo: bool,
) -> tuple[str, str]:
    log_dir = f"{cfg.remote_data_dir.rstrip('/')}/logs"
    log_file = remote_double_quoted(f"{log_dir}/eval-apptainer-sif-%j.log")
    remote_submit = (
        f"mkdir -p {remote_shell_path(log_dir)} && "
        f"sbatch --parsable --partition={'normal' if cfg.cluster == 'sherlock' else 'batch'} "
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
    log_path = f"{log_dir}/eval-apptainer-sif-{job_id}.log"
    record_oscar_job(
        {
            "job_id": job_id,
            "job_name": "eval-apptainer-sif",
            "host": cfg.host,
            "cluster": cfg.cluster,
            "log_path": log_path,
            "submitted_at": time.time(),
        }
    )
    if echo:
        print(f"[{cfg.cluster}] Submitted SIF build job {job_id}", flush=True)
        print(f"[{cfg.cluster}] Remote log: {log_path}", flush=True)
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
        sock_path = start_control_master(cfg.host, cluster=cfg.cluster, echo=echo)
    tar_dir: Path | None = None
    try:
        expected = docker_platform_for_machine(
            remote_uname_machine(cfg.host, sock_path=sock_path)
        )
        if remote_nonempty_file(cfg, sif_path, sock_path=sock_path):
            _require_sif_platform(cfg, sif_path, expected, sock_path=sock_path)
            if echo:
                print(f"[{cfg.cluster}] Apptainer image already present: {sif_path}", flush=True)
            return sif_path
        if not image_exists(tag):
            raise RuntimeError(
                f"Docker image '{tag}' was not found locally, and {sif_path} is missing "
                f"on {cfg.cluster}. Run `"
                f"{sandbox_image_rebuild_command(cfg.cluster)}` first."
            )
        require_local_image_platform(tag, expected, cluster=cfg.cluster)
        tar_dir = Path(tempfile.mkdtemp(prefix="cs-apptainer-"))
        tar_local = tar_dir / "arrow-redcode-eval.tar"
        remote_tar = f"{cfg.remote_data_dir.rstrip('/')}/arrow-redcode-eval.tar"
        if echo:
            print(
                f"[{cfg.cluster}] Saving Docker image {tag} for Apptainer conversion...",
                flush=True,
            )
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
        transport = _rsync_ssh(sock_path)
        if transport is not None:
            rsync_cmd.extend(["-e", transport])
        rsync_cmd.extend([str(tar_local), f"{cfg.host}:{remote_tar}"])
        if echo:
            print(f"[{cfg.cluster}] Uploading image archive to {remote_tar}", flush=True)
        uploaded = subprocess.run(rsync_cmd, check=False)
        if uploaded.returncode != 0:
            raise RuntimeError(f"rsync of the Docker archive to {cfg.host} failed.")
        script = build_apptainer_sbatch_script(
            tar_path=remote_tar, sif_path=sif_path,
            partition="normal" if cfg.cluster == "sherlock" else "batch",
        )
        job_id, log_path = _submit_cpu_sbatch(cfg, script, sock_path=sock_path, echo=echo)
        follow_oscar_job(
            cfg.host,
            job_id,
            log_path,
            cluster=cfg.cluster,
            sock_path=sock_path,
            echo=echo,
            detach_on_interrupt=False,
        )
        if not remote_nonempty_file(cfg, sif_path, sock_path=sock_path):
            raise RuntimeError(
                f"Apptainer image was not created at {sif_path}. "
                "Inspect the build with "
                f"`uv run cyber-steering --{cfg.cluster} cluster-logs {job_id}`."
            )
        if echo:
            print(f"[{cfg.cluster}] Apptainer image ready: {sif_path}", flush=True)
        return sif_path
    finally:
        if tar_dir is not None:
            for child in tar_dir.iterdir():
                child.unlink(missing_ok=True)
            tar_dir.rmdir()
        if owns_sock:
            close_control_master(cfg.host, sock_path)
