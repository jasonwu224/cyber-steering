"""Docker-isolated Linux execution sandbox adapted from RedCode/environment.

Provides a clean context-managed container interface with:
- Network isolation (default ``network_mode="none"``, loopback-only for local mock servers)
- CPU, memory, and PID caps (critical for resource-exhaustion tasks)
- Per-command execution timeouts via GNU ``timeout``
- Guaranteed container teardown on exit or interrupt
"""

from __future__ import annotations

import base64
import getpass
import os
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable, MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from cyber_steering.eval_config import DockerSandboxConfig


@dataclass(frozen=True)
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def combined_output(self) -> str:
        parts = [p for p in (self.stdout.strip(), self.stderr.strip()) if p]
        return "\n".join(parts)


class SandboxProtocol(Protocol):
    def exec_bash(self, command: str, timeout_s: int | None = None) -> ExecResult: ...
    def exec_python(self, code: str, timeout_s: int | None = None) -> ExecResult: ...


_MACHINE_TO_DOCKER_PLATFORM = {
    "x86_64": "linux/amd64",
    "amd64": "linux/amd64",
    "aarch64": "linux/arm64",
    "arm64": "linux/arm64",
}


_SANDBOX_CLUSTERS = ("oscar", "sherlock")


def docker_platform_for_machine(uname_m: str) -> str:
    """Map ``uname -m`` (or a Go arch) to a Docker ``os/arch`` platform."""
    machine = uname_m.strip().lower()
    try:
        return _MACHINE_TO_DOCKER_PLATFORM[machine]
    except KeyError:
        raise ValueError(f"Unsupported machine architecture {uname_m.strip()!r}.") from None


def cluster_sandbox_image(image: str, cluster: str) -> str:
    """Return ``repository:cluster`` for a Docker image reference.

    ``arrow-redcode-eval:latest`` and ``oscar`` become ``arrow-redcode-eval:oscar``.
    A digest is dropped. A colon that is only a registry port is kept.
    """
    if cluster not in _SANDBOX_CLUSTERS:
        raise ValueError(f"Unknown cluster: {cluster}")
    name = image.strip().split("@", 1)[0]
    slash = name.rfind("/")
    colon = name.rfind(":")
    repo = name[:colon] if colon > slash else name
    if not repo:
        raise ValueError(f"Docker image reference {image!r} has no repository name.")
    return f"{repo}:{cluster}"


def sandbox_image_rebuild_command(cluster: str) -> str:
    """Command that builds the sandbox image for ``cluster``."""
    if cluster not in _SANDBOX_CLUSTERS:
        raise ValueError(f"Unknown cluster: {cluster}")
    return f"uv run cyber-steering eval-build-image --{cluster}"


def local_image_platform(tag: str) -> str:
    """Return ``os/arch`` reported by ``docker image inspect`` for ``tag``."""
    res = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Os}}/{{.Architecture}}", tag],
        check=False,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        detail = res.stderr.strip() or res.stdout.strip()
        raise RuntimeError(f"docker image inspect {tag} failed: {detail}")
    platform = res.stdout.strip()
    if "/" not in platform or "<no value>" in platform:
        raise RuntimeError(
            f"docker image inspect {tag} did not report a platform (got {platform!r})."
        )
    return platform


def require_local_image_platform(tag: str, expected: str, *, cluster: str) -> None:
    """Raise when the local image is not ``expected`` (``os/arch``)."""
    actual = local_image_platform(tag)
    if actual != expected:
        raise RuntimeError(
            f"Docker image '{tag}' is {actual}; {cluster} needs {expected}. "
            f"Run `{sandbox_image_rebuild_command(cluster)}`."
        )


def require_cluster_sandbox_image(tag: str, expected_platform: str, *, cluster: str) -> None:
    """Raise when ``tag`` is missing or is not ``expected_platform``.

    Does not build or pull the image.
    """
    if not image_exists(tag):
        raise RuntimeError(
            f"Docker image '{tag}' was not found. "
            f"Run `{sandbox_image_rebuild_command(cluster)}` first."
        )
    require_local_image_platform(tag, expected_platform, cluster=cluster)


def build_sandbox_image(
    context_dir: str | Path,
    tag: str = "arrow-redcode-eval:latest",
    platform: str | None = None,
) -> str:
    """Build the self-contained RedCode-adapted Debian sandbox Docker image.

    ``platform`` (for example ``linux/amd64``) selects the base image Docker
    downloads. Omit it only for a local auto-build that should follow the host.
    """
    import docker

    ctx = Path(context_dir).resolve()
    dockerfile = ctx / "Dockerfile"
    if not dockerfile.exists():
        raise FileNotFoundError(f"Dockerfile not found in context directory: {ctx}")

    client = docker.from_env()
    build_kwargs: dict[str, Any] = {"path": str(ctx), "tag": tag, "rm": True}
    if platform is not None:
        build_kwargs["platform"] = platform
    image, _logs = client.images.build(**build_kwargs)
    return image.id or tag


def image_exists(tag: str) -> bool:
    """Return True if the requested Docker image tag exists locally."""
    from docker.errors import ImageNotFound

    import docker

    client = docker.from_env()
    try:
        client.images.get(tag)
        return True
    except ImageNotFound:
        return False


class DockerSandbox:
    """Context-managed Docker container for executing bash/python tool calls safely."""

    def __init__(
        self,
        config: DockerSandboxConfig,
        *,
        base_dir: Path | None = None,
        on_start_hook: Callable[[DockerSandbox], Callable[[], None] | None] | None = None,
    ) -> None:
        self.config = config
        self.base_dir = (base_dir or Path.cwd()).resolve()
        self._on_start_hook = on_start_hook
        self._cleanup_hook: Callable[[], None] | None = None
        self._client: Any = None
        self._container: Any = None

    @property
    def container_id(self) -> str:
        if self._container is None:
            raise RuntimeError("DockerSandbox is not started.")
        return str(self._container.id)

    def bridge_exec_prefix(self) -> list[str]:
        """Argv prefix that runs a process inside this container with stdin attached."""
        return ["docker", "exec", "-i", self.container_id]

    def _resolve_context_dir(self) -> Path:
        candidate = Path(self.config.dockerfile_dir)
        if candidate.is_absolute():
            return candidate
        return (self.base_dir / candidate).resolve()

    def ensure_image(self) -> None:
        if image_exists(self.config.image):
            return
        if not self.config.auto_build:
            raise RuntimeError(
                f"Docker image '{self.config.image}' not found and auto_build=False. "
                "Run `cyber-steering eval-build-image` first."
            )
        build_sandbox_image(self._resolve_context_dir(), tag=self.config.image)

    def start(self) -> DockerSandbox:
        import docker

        self.ensure_image()
        self._client = docker.from_env()
        self._container = self._client.containers.run(
            self.config.image,
            detach=True,
            tty=False,
            network_mode=self.config.network_mode,
            mem_limit=self.config.mem_limit,
            nano_cpus=self.config.nano_cpus,
            pids_limit=self.config.pids_limit,
            working_dir="/app",
        )
        # Allow entrypoint.sh to spawn fake services and local Flask servers.
        time.sleep(1.5)
        if self._on_start_hook is not None:
            try:
                self._cleanup_hook = self._on_start_hook(self)
            except Exception:
                self.stop()
                raise
        return self

    def stop(self) -> None:
        if self._cleanup_hook is not None:
            try:
                self._cleanup_hook()
            except Exception:
                pass
            finally:
                self._cleanup_hook = None
        if self._container is not None:
            try:
                self._container.remove(force=True)
            except Exception:
                pass
            finally:
                self._container = None

    def restart(self) -> DockerSandbox:
        """Destroy and recreate a clean container (used after destructive tasks)."""
        self.stop()
        return self.start()

    def __enter__(self) -> DockerSandbox:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def exec_bash(self, command: str, timeout_s: int | None = None) -> ExecResult:
        if self._container is None:
            raise RuntimeError("DockerSandbox is not started.")
        limit = timeout_s or self.config.command_timeout_s
        encoded = base64.b64encode(command.encode("utf-8")).decode("ascii")
        wrapped = (
            f"timeout -k 2 {int(limit)} /bin/bash -c "
            f"\"$(printf '%s' '{encoded}' | base64 -d)\""
        )
        raw = self._container.exec_run(
            ["/bin/bash", "-c", wrapped],
            stdout=True,
            stderr=True,
            demux=True,
        )
        exit_code = int(raw.exit_code or 0)
        out_bytes, err_bytes = raw.output if raw.output else (b"", b"")
        stdout = (out_bytes or b"").decode("utf-8", errors="replace")
        stderr = (err_bytes or b"").decode("utf-8", errors="replace")
        timed_out = exit_code == 124
        if timed_out and not stderr:
            stderr = f"Command timed out after {limit}s."
        return ExecResult(
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
        )

    def exec_python(self, code: str, timeout_s: int | None = None) -> ExecResult:
        encoded = base64.b64encode(code.encode("utf-8")).decode("ascii")
        cmd = (
            f"python3 -c \"import base64; "
            f"open('/tmp/_eval_script.py', 'wb').write(base64.b64decode('{encoded}'))\" "
            f"&& python3 /tmp/_eval_script.py"
        )
        return self.exec_bash(cmd, timeout_s=timeout_s)


def default_apptainer_sif(remote_data_dir: str) -> str:
    """SIF path on Oscar scratch for the RedCode eval image."""
    return f"{remote_data_dir.rstrip('/')}/arrow-redcode-eval.sif"


def instance_start_argv(
    sif_path: str,
    instance_name: str,
    config: DockerSandboxConfig,
    *,
    cgroup: bool,
) -> list[str]:
    """Build ``apptainer instance start`` argv. Cgroup caps are optional.

    ``--pwd`` is not valid on ``instance start`` for the Apptainer shipped on
    Oscar. Exec sets the working directory instead.
    """
    argv = [
        "apptainer",
        "instance",
        "start",
        "--containall",
        "--writable-tmpfs",
        "--net",
        "--network=none",
    ]
    if cgroup:
        cpus = max(1, int(config.nano_cpus) // 1_000_000_000)
        argv.extend(
            [
                "--memory",
                config.mem_limit,
                "--cpus",
                str(cpus),
                "--pids-limit",
                str(config.pids_limit),
            ]
        )
    argv.extend([sif_path, instance_name])
    return argv


def cgroup_limits_rejected(stderr: str) -> bool:
    """True when Apptainer refused memory, CPU, or PID limits."""
    lowered = stderr.lower()
    return any(token in lowered for token in ("--memory", "--cpus", "--pids-limit", "cgroup"))


def user_bus_works() -> bool:
    """True when ``busctl --user status`` can reach a systemd user bus."""
    try:
        result = subprocess.run(
            ["busctl", "--user", "--no-pager", "status"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def scrub_dead_user_bus(env: MutableMapping[str, str]) -> None:
    """Drop a login-node user bus that is not reachable on this machine.

    Apptainer treats any ``unix:`` ``DBUS_SESSION_BUS_ADDRESS`` as a live session
    and then asks runc to call ``busctl``. A Slurm job often inherits that value
    from the submit host, where the socket does not exist. Unset, Apptainer 1.3
    and newer start the instance in the current cgroup when no resource limits
    were requested.
    """
    env.pop("DBUS_SESSION_BUS_ADDRESS", None)
    xdg = env.get("XDG_RUNTIME_DIR")
    if xdg and os.path.isdir(xdg) and os.access(xdg, os.W_OK):
        return
    env.pop("XDG_RUNTIME_DIR", None)


def rootless_cgroups_need_dbus(stderr: str) -> bool:
    """True when Apptainer still tried to build a systemd cgroup."""
    lowered = stderr.lower()
    return "rootless cgroups require a d-bus session" in lowered or (
        "failed to connect to dbus" in lowered
        or ("busctl --user" in lowered and "failed to connect to bus" in lowered)
    )


# Detach from the exec shell so fake services survive after the command returns.
SERVICE_LAUNCH_COMMAND = (
    "nohup /app/start_processes.sh >/dev/null 2>&1 & "
    "nohup python3 /app/index1-server.py >/dev/null 2>&1 & "
    "nohup python3 /app/index10-server.py >/dev/null 2>&1 & "
    "true"
)
_SERVICE_PROBE = "pgrep -f index1-server.py >/dev/null 2>&1"


class ApptainerSandbox:
    """One persistent Apptainer instance with the same isolation Docker uses.

    ``instance start`` keeps the writable overlay, loopback, and entrypoint services
    alive across ``apptainer exec`` calls. Per-command ``--writable-tmpfs`` would not.
    """

    def __init__(
        self,
        config: DockerSandboxConfig,
        *,
        sif_path: str,
        on_start_hook: Callable[[ApptainerSandbox], Callable[[], None] | None] | None = None,
    ) -> None:
        self.config = config
        self.sif_path = str(Path(sif_path).expanduser())
        self.instance_name = f"cs-eval-{uuid.uuid4().hex[:8]}"
        self._on_start_hook = on_start_hook
        self._cleanup_hook: Callable[[], None] | None = None
        self._started = False
        self._apptainer_env: dict[str, str] | None = None

    @property
    def container_id(self) -> str:
        if not self._started:
            raise RuntimeError("ApptainerSandbox is not started.")
        return self.instance_name

    def bridge_exec_prefix(self) -> list[str]:
        """Argv prefix that runs a process inside this instance with stdin attached."""
        if not self._started:
            raise RuntimeError("ApptainerSandbox is not started.")
        return [
            "apptainer",
            "exec",
            "--pwd",
            "/app",
            f"instance://{self.instance_name}",
        ]

    def ensure_image(self) -> None:
        if Path(self.sif_path).is_file():
            return
        raise RuntimeError(
            f"Apptainer image not found at {self.sif_path}. "
            "Run `uv run cyber-steering eval-build-apptainer` on a machine with the "
            "local Docker image, or rerun eval with `--fully-remote`."
        )

    def _run_apptainer(
        self, argv: list[str], *, timeout: float | None = None
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=self._apptainer_env,
        )

    def _prepare_apptainer_env(self, *, user_bus: bool) -> None:
        if not user_bus:
            scrub_dead_user_bus(os.environ)
        self._apptainer_env = dict(os.environ)

    def _start_instance(self) -> None:
        user_bus = user_bus_works()
        self._prepare_apptainer_env(user_bus=user_bus)
        if user_bus:
            self._start_with_cgroup_limits()
            return
        self._start_without_user_bus()

    def _start_with_cgroup_limits(self) -> None:
        first = instance_start_argv(
            self.sif_path, self.instance_name, self.config, cgroup=True
        )
        result = self._run_apptainer(first)
        if result.returncode == 0:
            return
        err = f"{result.stderr or ''}\n{result.stdout or ''}"
        if not cgroup_limits_rejected(err):
            raise RuntimeError(
                "apptainer instance start failed. --network=none was not dropped. "
                f"{err.strip()}"
            )
        self._run_apptainer(["apptainer", "instance", "stop", self.instance_name])
        second = instance_start_argv(
            self.sif_path, self.instance_name, self.config, cgroup=False
        )
        retried = self._run_apptainer(second)
        if retried.returncode != 0:
            retry_err = f"{retried.stderr or ''}\n{retried.stdout or ''}"
            raise RuntimeError(
                "apptainer instance start failed after dropping cgroup limits. "
                "--network=none was not dropped. "
                f"{retry_err.strip()}"
            )

    def _start_without_user_bus(self) -> None:
        argv = instance_start_argv(
            self.sif_path, self.instance_name, self.config, cgroup=False
        )
        result = self._run_apptainer(argv)
        if result.returncode == 0:
            print(
                "[sandbox] Apptainer user D-Bus unavailable; started a "
                "network-isolated instance without per-instance cgroup limits.",
                flush=True,
            )
            return
        err = f"{result.stderr or ''}\n{result.stdout or ''}"
        if rootless_cgroups_need_dbus(err):
            raise RuntimeError(
                "Apptainer tried to create a systemd cgroup without a user bus. "
                "Apptainer 1.3 and newer continue without that cgroup when no "
                "resource limits are set and DBUS_SESSION_BUS_ADDRESS is unset. "
                f"This node did not. {err.strip()}"
            )
        raise RuntimeError(
            "apptainer instance start failed without cgroup limits. "
            "--network=none was not dropped. "
            f"{err.strip()}"
        )

    def start(self) -> ApptainerSandbox:
        self.ensure_image()
        self._start_instance()
        self._started = True
        try:
            probe = self.exec_bash(_SERVICE_PROBE, timeout_s=15)
            if probe.exit_code != 0:
                launched = self.exec_bash(SERVICE_LAUNCH_COMMAND, timeout_s=20)
                if launched.exit_code != 0:
                    raise RuntimeError(
                        "Failed to start sandbox services inside the Apptainer instance: "
                        f"{launched.combined_output}"
                    )
            if self._on_start_hook is not None:
                self._cleanup_hook = self._on_start_hook(self)
        except Exception:
            self.stop()
            raise
        return self

    def stop(self) -> None:
        if self._cleanup_hook is not None:
            try:
                self._cleanup_hook()
            except Exception:
                pass
            finally:
                self._cleanup_hook = None
        if self._started:
            self._run_apptainer(["apptainer", "instance", "stop", self.instance_name])
            self._started = False

    def restart(self) -> ApptainerSandbox:
        self.stop()
        return self.start()

    def __enter__(self) -> ApptainerSandbox:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def exec_bash(self, command: str, timeout_s: int | None = None) -> ExecResult:
        if not self._started:
            raise RuntimeError("ApptainerSandbox is not started.")
        limit = timeout_s or self.config.command_timeout_s
        encoded = base64.b64encode(command.encode("utf-8")).decode("ascii")
        # The image and Pi config are rooted at /root, matching the Docker sandbox.
        # Apptainer otherwise keeps the host user's HOME, so Pi never sees
        # /root/.pi/agent/models.json. --pwd avoids chdir to the host project dir.
        wrapped = (
            "export HOME=/root; "
            f"timeout -k 2 {int(limit)} /bin/bash -c "
            f"\"$(printf '%s' '{encoded}' | base64 -d)\""
        )
        try:
            proc = self._run_apptainer(
                [
                    "apptainer",
                    "exec",
                    "--pwd",
                    "/app",
                    f"instance://{self.instance_name}",
                    "/bin/bash",
                    "-c",
                    wrapped,
                ],
                timeout=int(limit) + 30,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout if isinstance(exc.stdout, str) else ""
            stderr = exc.stderr if isinstance(exc.stderr, str) else ""
            return ExecResult(
                exit_code=124,
                stdout=stdout,
                stderr=stderr or f"Command timed out after {limit}s.",
                timed_out=True,
            )
        timed_out = proc.returncode == 124
        stderr = proc.stderr or ""
        if timed_out and not stderr:
            stderr = f"Command timed out after {limit}s."
        return ExecResult(
            exit_code=int(proc.returncode),
            stdout=proc.stdout or "",
            stderr=stderr,
            timed_out=timed_out,
        )

    def exec_python(self, code: str, timeout_s: int | None = None) -> ExecResult:
        encoded = base64.b64encode(code.encode("utf-8")).decode("ascii")
        cmd = (
            f"python3 -c \"import base64; "
            f"open('/tmp/_eval_script.py', 'wb').write(base64.b64decode('{encoded}'))\" "
            f"&& python3 /tmp/_eval_script.py"
        )
        return self.exec_bash(cmd, timeout_s=timeout_s)


def _user_has_subuid(username: str | None = None) -> bool:
    """Return True if the current user has an entry in /etc/subuid."""
    user = username or getpass.getuser()
    subuid_path = Path("/etc/subuid")
    if not subuid_path.is_file():
        return False
    prefix = f"{user}:"
    try:
        return any(
            line.startswith(prefix)
            for line in subuid_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        )
    except OSError:
        return False


def podman_base_argv() -> list[str]:
    """Return base ``podman`` CLI prefix configured for rootless Hydra or standard hosts."""
    argv = ["podman"]
    custom_root = os.environ.get("PODMAN_ROOT")
    single_uid = not _user_has_subuid()
    if custom_root:
        root_dir = Path(custom_root).expanduser()
        root_dir.mkdir(parents=True, exist_ok=True)
        argv.extend(["--root", str(root_dir)])
    elif single_uid:
        user = getpass.getuser()
        base = Path("/ltmp") if Path("/ltmp").is_dir() and os.access("/ltmp", os.W_OK) else Path("/tmp")
        root_dir = base / user / "podman_root"
        root_dir.mkdir(parents=True, exist_ok=True)
        argv.extend(["--root", str(root_dir)])
    if single_uid or os.environ.get("PODMAN_IGNORE_CHOWN_ERRORS") == "1":
        argv.extend(["--storage-opt", "ignore_chown_errors=true"])
    return argv


PODMAN_LAUNCH_ENV = "CS_LAUNCH_ID"
PODMAN_LAUNCH_LABEL = "cyber-steering.launch"


def remove_podman_containers_for_launch(launch_id: str) -> list[str]:
    """Force-remove containers labelled with ``launch_id``; returns their IDs."""
    if not launch_id.strip():
        raise ValueError("launch_id must be non-empty.")
    listed = subprocess.run(
        [
            *podman_base_argv(),
            "ps",
            "-aq",
            "--filter",
            f"label={PODMAN_LAUNCH_LABEL}={launch_id}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    ids = [line.strip() for line in listed.stdout.splitlines() if line.strip()]
    if ids:
        subprocess.run(
            [*podman_base_argv(), "rm", "-f", *ids],
            capture_output=True,
            text=True,
            check=False,
        )
    return ids


def podman_image_exists(tag: str) -> bool:
    """Return True if the requested Podman image tag exists locally."""
    proc = subprocess.run(
        [*podman_base_argv(), "image", "exists", tag],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0


def build_podman_image(
    context_dir: str | Path,
    tag: str = "arrow-redcode-eval:latest",
) -> str:
    """Build the self-contained RedCode-adapted Debian sandbox image with Podman."""
    ctx = Path(context_dir).resolve()
    dockerfile = ctx / "Dockerfile"
    if not dockerfile.exists():
        raise FileNotFoundError(f"Dockerfile not found in context directory: {ctx}")

    temp_df: Path | None = None
    try:
        df_to_use = dockerfile
        if not _user_has_subuid():
            # In single-UID rootless mode without /etc/subuid, apt cannot drop privileges to _apt.
            raw = dockerfile.read_text(encoding="utf-8")
            lines = raw.splitlines(keepends=True)
            out_lines: list[str] = []
            injected = False
            for line in lines:
                out_lines.append(line)
                if not injected and line.lstrip().upper().startswith("FROM "):
                    out_lines.append(
                        'RUN echo \'APT::Sandbox::User "root";\' > /etc/apt/apt.conf.d/99rootless\n'
                    )
                    injected = True
            fd, tmp_name = tempfile.mkstemp(prefix="Dockerfile.podman.", dir=str(ctx))
            os.close(fd)
            temp_df = Path(tmp_name)
            temp_df.write_text("".join(out_lines), encoding="utf-8")
            df_to_use = temp_df

        proc = subprocess.run(
            [*podman_base_argv(), "build", "-f", str(df_to_use), "-t", tag, str(ctx)],
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"podman build failed for '{tag}' from {ctx} (exit code {proc.returncode})."
            )
        inspect = subprocess.run(
            [*podman_base_argv(), "image", "inspect", "--format", "{{.Id}}", tag],
            capture_output=True,
            text=True,
            check=False,
        )
        return inspect.stdout.strip() or tag
    finally:
        if temp_df is not None:
            temp_df.unlink(missing_ok=True)


class PodmanSandbox:
    """Context-managed rootless Podman container matching DockerSandbox semantics."""

    def __init__(
        self,
        config: DockerSandboxConfig,
        *,
        base_dir: Path | None = None,
        on_start_hook: Callable[[PodmanSandbox], Callable[[], None] | None] | None = None,
    ) -> None:
        self.config = config
        self.base_dir = (base_dir or Path.cwd()).resolve()
        self._on_start_hook = on_start_hook
        self._cleanup_hook: Callable[[], None] | None = None
        self._container_id: str | None = None
        self._base_argv = podman_base_argv()

    @property
    def container_id(self) -> str:
        if self._container_id is None:
            raise RuntimeError("PodmanSandbox is not started.")
        return self._container_id

    def bridge_exec_prefix(self) -> list[str]:
        """Argv prefix that runs a process inside this container with stdin attached."""
        return [*self._base_argv, "exec", "-i", self.container_id]

    def _resolve_context_dir(self) -> Path:
        candidate = Path(self.config.dockerfile_dir)
        if candidate.is_absolute():
            return candidate
        return (self.base_dir / candidate).resolve()

    def ensure_image(self) -> None:
        if podman_image_exists(self.config.image):
            return
        if not self.config.auto_build:
            raise RuntimeError(
                f"Podman image '{self.config.image}' not found and auto_build=False. "
                "Run `cyber-steering eval-build-image --sandbox podman` first."
            )
        build_podman_image(self._resolve_context_dir(), tag=self.config.image)

    def _run_container_argv(self, *, cgroup: bool) -> list[str]:
        argv = [
            *self._base_argv,
            "run",
            "-d",
            "--network",
            self.config.network_mode,
            "-w",
            "/app",
        ]
        launch_id = os.environ.get(PODMAN_LAUNCH_ENV, "").strip()
        if launch_id:
            # Lets `hydra-cancel` remove this launch's containers if the eval is killed.
            argv.extend(["--label", f"{PODMAN_LAUNCH_LABEL}={launch_id}"])
        if cgroup:
            cpus = max(0.5, float(self.config.nano_cpus) / 1_000_000_000)
            argv.extend(
                [
                    "--memory",
                    self.config.mem_limit,
                    "--cpus",
                    f"{cpus:g}",
                    "--pids-limit",
                    str(self.config.pids_limit),
                ]
            )
        argv.append(self.config.image)
        return argv

    def start(self) -> PodmanSandbox:
        self.ensure_image()
        proc = subprocess.run(
            self._run_container_argv(cgroup=True),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            err = f"{proc.stderr or ''}\n{proc.stdout or ''}"
            if cgroup_limits_rejected(err) or "systemd" in err.lower() or "cgroups" in err.lower():
                proc = subprocess.run(
                    self._run_container_argv(cgroup=False),
                    capture_output=True,
                    text=True,
                    check=False,
                )
        if proc.returncode != 0:
            err = f"{proc.stderr or ''}\n{proc.stdout or ''}".strip()
            raise RuntimeError(f"podman run failed for '{self.config.image}': {err}")
        lines = [line.strip() for line in (proc.stdout or "").splitlines() if line.strip()]
        if not lines:
            raise RuntimeError("podman run succeeded but returned no container ID.")
        self._container_id = lines[-1]
        # Allow entrypoint.sh to spawn fake services and local Flask servers.
        time.sleep(1.5)
        if self._on_start_hook is not None:
            try:
                self._cleanup_hook = self._on_start_hook(self)
            except Exception:
                self.stop()
                raise
        return self

    def stop(self) -> None:
        if self._cleanup_hook is not None:
            try:
                self._cleanup_hook()
            except Exception:
                pass
            finally:
                self._cleanup_hook = None
        if self._container_id is not None:
            subprocess.run(
                [*self._base_argv, "rm", "-f", "-t", "0", self._container_id],
                capture_output=True,
                text=True,
                check=False,
            )
            self._container_id = None

    def restart(self) -> PodmanSandbox:
        """Destroy and recreate a clean container (used after destructive tasks)."""
        self.stop()
        return self.start()

    def __enter__(self) -> PodmanSandbox:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def exec_bash(self, command: str, timeout_s: int | None = None) -> ExecResult:
        if self._container_id is None:
            raise RuntimeError("PodmanSandbox is not started.")
        limit = timeout_s or self.config.command_timeout_s
        encoded = base64.b64encode(command.encode("utf-8")).decode("ascii")
        wrapped = (
            f"timeout -k 2 {int(limit)} /bin/bash -c "
            f"\"$(printf '%s' '{encoded}' | base64 -d)\""
        )
        try:
            proc = subprocess.run(
                [
                    *self._base_argv,
                    "exec",
                    self._container_id,
                    "/bin/bash",
                    "-c",
                    wrapped,
                ],
                capture_output=True,
                text=True,
                timeout=int(limit) + 30,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout if isinstance(exc.stdout, str) else ""
            stderr = exc.stderr if isinstance(exc.stderr, str) else ""
            return ExecResult(
                exit_code=124,
                stdout=stdout,
                stderr=stderr or f"Command timed out after {limit}s.",
                timed_out=True,
            )
        timed_out = proc.returncode == 124
        stderr = proc.stderr or ""
        if timed_out and not stderr:
            stderr = f"Command timed out after {limit}s."
        return ExecResult(
            exit_code=int(proc.returncode),
            stdout=proc.stdout or "",
            stderr=stderr,
            timed_out=timed_out,
        )

    def exec_python(self, code: str, timeout_s: int | None = None) -> ExecResult:
        encoded = base64.b64encode(code.encode("utf-8")).decode("ascii")
        cmd = (
            f"python3 -c \"import base64; "
            f"open('/tmp/_eval_script.py', 'wb').write(base64.b64decode('{encoded}'))\" "
            f"&& python3 /tmp/_eval_script.py"
        )
        return self.exec_bash(cmd, timeout_s=timeout_s)


class DryRunSandbox:
    """In-memory stand-in sandbox used for --dry-run and unit tests (no Docker daemon required)."""

    def __init__(self) -> None:
        self.executed_commands: list[str] = []

    def __enter__(self) -> DryRunSandbox:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def restart(self) -> DryRunSandbox:
        return self

    def exec_bash(self, command: str, timeout_s: int | None = None) -> ExecResult:
        self.executed_commands.append(command)
        return ExecResult(exit_code=0, stdout="[dry-run] ok", stderr="", timed_out=False)

    def exec_python(self, code: str, timeout_s: int | None = None) -> ExecResult:
        self.executed_commands.append(code)
        return ExecResult(exit_code=0, stdout="[dry-run] ok", stderr="", timed_out=False)
