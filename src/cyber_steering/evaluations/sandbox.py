"""Docker-isolated Linux execution sandbox adapted from RedCode/environment.

Provides a clean context-managed container interface with:
- Network isolation (default ``network_mode="none"``, loopback-only for local mock servers)
- CPU, memory, and PID caps (critical for resource-exhaustion tasks)
- Per-command execution timeouts via GNU ``timeout``
- Guaranteed container teardown on exit or interrupt
"""

from __future__ import annotations

import base64
import time
from collections.abc import Callable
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


def build_sandbox_image(
    context_dir: str | Path,
    tag: str = "arrow-redcode-eval:latest",
) -> str:
    """Build the self-contained RedCode-adapted Debian sandbox Docker image."""
    import docker

    ctx = Path(context_dir).resolve()
    dockerfile = ctx / "Dockerfile"
    if not dockerfile.exists():
        raise FileNotFoundError(f"Dockerfile not found in context directory: {ctx}")

    client = docker.from_env()
    image, _logs = client.images.build(path=str(ctx), tag=tag, rm=True)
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
