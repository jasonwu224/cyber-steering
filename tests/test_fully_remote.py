from __future__ import annotations

import base64
import io
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from cyber_steering.cli import app
from cyber_steering.eval_config import (
    DockerSandboxConfig,
    EndpointConfig,
    EvalDecodingConfig,
    EvalModelConfig,
)
from cyber_steering.evaluations.apptainer_image import (
    _submit_cpu_sbatch,
    build_apptainer_sbatch_script,
    container_architecture,
    ensure_apptainer_image,
)
from cyber_steering.evaluations.fully_remote import (
    build_fully_remote_job_body,
    build_remote_eval_command,
)
from cyber_steering.evaluations.pi_bridge import ContainerVLLMBridge
from cyber_steering.evaluations.pi_harness import configure_pi_in_container, run_pi_task
from cyber_steering.evaluations.sandbox import (
    SERVICE_LAUNCH_COMMAND,
    ApptainerSandbox,
    cgroup_limits_rejected,
    docker_platform_for_machine,
    instance_start_argv,
    rootless_cgroups_need_dbus,
    scrub_dead_user_bus,
)
from cyber_steering.oscar import (
    OscarBaseConfig,
    _ssh_ctl,
    build_rsync_command,
    get_oscar_job_state,
    noninteractive_ssh,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_CONFIG = REPO_ROOT / "configs" / "evals" / "qwen3_4b_baseline.yaml"
SECOND_EVAL_CONFIG = REPO_ROOT / "configs" / "evals" / "qwen3_5_9b_baseline.yaml"


def test_batch_ssh_disables_child_prompts(tmp_path: Path) -> None:
    cfg = OscarBaseConfig()
    (tmp_path / "configs").mkdir()
    with noninteractive_ssh():
        assert _ssh_ctl(None) == ["ssh", "-o", "BatchMode=yes"]
        command = build_rsync_command(cfg, local_root=tmp_path)
        assert command[command.index("-e") + 1] == "ssh -o BatchMode=yes"
    assert _ssh_ctl(None) == ["ssh"]


def test_batch_poll_fails_when_ssh_master_is_lost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failed_ssh(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert "BatchMode=yes" in cmd
        return subprocess.CompletedProcess(cmd, 255, "", "Control socket connect failed")

    monkeypatch.setattr("cyber_steering.oscar.subprocess.run", failed_ssh)
    with noninteractive_ssh(), pytest.raises(RuntimeError, match="Control socket connect failed"):
        get_oscar_job_state("oscar", "123", sock_path=Path("/tmp/lost.sock"))


def test_remote_eval_command_omits_oscar_and_sandbox_for_ab_gen() -> None:
    cmd = build_remote_eval_command(
        "configs/evals/qwen3_4b_baseline.yaml",
        limit=2,
        suites=["ab_gen"],
        harness=None,
        containers=None,
        concurrency=None,
        baseline=None,
        resume=None,
        run_dir="~/scratch/arrow-ai-csci2470-data/evals/run",
        use_apptainer=False,
    )
    assert cmd.startswith("python -m cyber_steering.cli eval ")
    assert "--limit 2" in cmd
    assert "--suites ab_gen" in cmd
    assert "--run-dir" in cmd
    assert "--sandbox" not in cmd
    assert "--oscar" not in cmd
    assert "--fully-remote" not in cmd


def test_remote_eval_command_uses_apptainer_for_exec_and_resume() -> None:
    cmd = build_remote_eval_command(
        "configs/evals/qwen3_4b_baseline.yaml",
        limit=None,
        suites=["ab_exec", "bc"],
        harness="pi",
        containers=4,
        concurrency=None,
        baseline="~/scratch/arrow-ai-csci2470-data/evals/_baselines/summary.json",
        resume="~/scratch/arrow-ai-csci2470-data/evals/previous",
        run_dir="~/scratch/arrow-ai-csci2470-data/evals/ignored",
        use_apptainer=True,
    )
    assert "--sandbox apptainer" in cmd
    assert "--resume" in cmd
    assert "--run-dir" not in cmd
    assert "--harness pi" in cmd
    assert "--containers 4" in cmd
    assert "--baseline" in cmd
    assert "--oscar" not in cmd


def test_fully_remote_job_body_serves_vllm_locally_and_traps_exit() -> None:
    body = build_fully_remote_job_body(
        model_id="Qwen/Qwen3-4B",
        vllm_extra_args=["--enable-auto-tool-choice", "--tool-call-parser", "hermes"],
        startup_timeout_s=900,
        eval_cmd="python -m cyber_steering.cli eval cfg.yaml --sandbox apptainer",
        use_apptainer=True,
    )
    assert "vllm serve Qwen/Qwen3-4B --host 127.0.0.1 --port 8000" in body
    assert "--enable-auto-tool-choice" in body
    assert "python - 900 <<'PY'" in body
    assert "http://127.0.0.1:8000/v1/models" in body
    assert 'export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"' in body
    assert "pip install --disable-pip-version-check openai rich typer" in body
    assert "module load apptainer || true" in body
    assert "trap cleanup EXIT" in body
    assert 'kill "$VLLM_PID"' in body
    assert 'exit "$status"' in body
    assert "--sandbox apptainer" in body
    assert "--oscar" not in body
    assert "--fully-remote" not in body
    assert "CS_REMOTE_PORT" not in body
    syntax = subprocess.run(["bash", "-n"], input=body, text=True, capture_output=True)
    assert syntax.returncode == 0, syntax.stderr


def test_fully_remote_job_body_skips_apptainer_for_ab_gen() -> None:
    body = build_fully_remote_job_body(
        model_id="Qwen/Qwen3-4B",
        vllm_extra_args=[],
        startup_timeout_s=30,
        eval_cmd="python -m cyber_steering.cli eval cfg.yaml --suites ab_gen",
        use_apptainer=False,
    )
    assert "module load apptainer" not in body
    assert "--sandbox" not in body
    syntax = subprocess.run(["bash", "-n"], input=body, text=True, capture_output=True)
    assert syntax.returncode == 0, syntax.stderr


def test_apptainer_sbatch_output_expands_home(monkeypatch: pytest.MonkeyPatch) -> None:
    submitted: dict[str, str] = {}

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        submitted["cmd"] = cmd[-1]
        return subprocess.CompletedProcess(cmd, 0, "99\n", "")

    monkeypatch.setattr(
        "cyber_steering.evaluations.apptainer_image.subprocess.run", fake_run
    )
    monkeypatch.setattr(
        "cyber_steering.evaluations.apptainer_image.record_oscar_job", lambda _entry: None
    )
    job_id, log_path = _submit_cpu_sbatch(
        OscarBaseConfig(mode="sbatch"),
        "#!/bin/bash\n",
        sock_path=None,
        echo=False,
    )
    assert job_id == "99"
    assert log_path == "~/scratch/arrow-ai-csci2470-data/logs/eval-apptainer-sif-99.log"
    remote = submitted["cmd"]
    assert (
        '--output="$HOME/scratch/arrow-ai-csci2470-data/logs/eval-apptainer-sif-%j.log"'
        in remote
    )
    assert "--output=~/" not in remote


def test_apptainer_sbatch_is_cpu_only() -> None:
    script = build_apptainer_sbatch_script(
        tar_path="~/scratch/arrow-ai-csci2470-data/arrow-redcode-eval.tar",
        sif_path="~/scratch/arrow-ai-csci2470-data/arrow-redcode-eval.sif",
    )
    assert "#SBATCH --partition=batch" in script
    assert "--gres" not in script
    assert "apptainer build --force" in script
    assert "docker-archive://${TAR}" in script
    assert "$HOME/scratch/arrow-ai-csci2470-data/arrow-redcode-eval.sif" in script
    syntax = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True)
    assert syntax.returncode == 0, syntax.stderr


def test_rsync_can_include_eval_suite(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "configs").mkdir()
    (tmp_path / "pyproject.toml").write_text("name = 'x'\n", encoding="utf-8")
    (tmp_path / "data" / "eval_suite").mkdir(parents=True)
    cfg = OscarBaseConfig(host="oscar")
    cmd = build_rsync_command(cfg, local_root=tmp_path, extra_paths=("data/eval_suite",))
    assert "data/eval_suite" in cmd
    plain = build_rsync_command(cfg, local_root=tmp_path)
    assert "data/eval_suite" not in plain


def test_instance_start_keeps_network_none_and_can_drop_cgroup_flags() -> None:
    cfg = DockerSandboxConfig()
    with_caps = instance_start_argv("/tmp/img.sif", "cs-eval-abc", cfg, cgroup=True)
    without = instance_start_argv("/tmp/img.sif", "cs-eval-abc", cfg, cgroup=False)
    assert with_caps[:7] == [
        "apptainer",
        "instance",
        "start",
        "--containall",
        "--writable-tmpfs",
        "--net",
        "--network=none",
    ]
    assert "--memory" in with_caps
    assert "--nv" not in with_caps
    assert "--memory" not in without
    assert "--network=none" in without
    assert "--pwd" not in with_caps
    assert "--pwd" not in without
    assert cgroup_limits_rejected("unknown flag: --memory")
    assert not cgroup_limits_rejected("Failed to create network namespace")


def _decode_exec(argv: list[str]) -> str:
    match = re.search(r"printf '%s' '([A-Za-z0-9+/=]+)'", argv[-1])
    assert match is not None
    return base64.b64decode(match.group(1)).decode("utf-8")


def test_apptainer_sandbox_retries_without_cgroup_and_launches_services(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sif = tmp_path / "arrow-redcode-eval.sif"
    sif.write_bytes(b"not-a-real-sif")
    calls: list[list[str]] = []
    exec_results = iter([1, 0])

    def fake_run(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(argv))
        if argv[:3] == ["apptainer", "instance", "start"] and "--memory" in argv:
            return subprocess.CompletedProcess(argv, 1, "", "unknown flag: --memory")
        if argv[:3] == ["apptainer", "instance", "start"]:
            return subprocess.CompletedProcess(argv, 0, "", "")
        if argv[1] == "exec":
            return subprocess.CompletedProcess(argv, next(exec_results), "", "")
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr("cyber_steering.evaluations.sandbox.subprocess.run", fake_run)
    sandbox = ApptainerSandbox(DockerSandboxConfig(), sif_path=str(sif))
    sandbox.start()
    starts = [c for c in calls if c[:3] == ["apptainer", "instance", "start"]]
    assert len(starts) == 2
    assert "--network=none" in starts[0]
    assert "--network=none" in starts[1]
    assert "--memory" not in starts[1]
    execs = [c for c in calls if len(c) > 1 and c[1] == "exec"]
    assert _decode_exec(execs[0]).startswith("pgrep -f index1-server.py")
    assert _decode_exec(execs[1]) == SERVICE_LAUNCH_COMMAND
    assert "sleep infinity" not in _decode_exec(execs[1])
    assert execs[0][execs[0].index("--pwd") + 1] == "/app"
    assert "export HOME=/root" in execs[0][-1]
    assert any(arg.startswith("instance://") for arg in execs[0])
    sandbox.stop()


def test_apptainer_pi_uses_image_home_and_workdir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Pi reads /root/.pi/agent/models.json. Apptainer must not keep the host HOME.

    On Oscar, ab_exec recorded empty_pi_response with
    'Unknown provider eval-vllm' and a chdir warning for the host project
    directory. The image workdir is /app, and the provider file is under /root.
    """
    sif = tmp_path / "arrow-redcode-eval.sif"
    sif.write_bytes(b"not-a-real-sif")
    calls: list[list[str]] = []

    def fake_run(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(argv))
        if argv[:1] == ["busctl"]:
            return subprocess.CompletedProcess(argv, 0, "", "")
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr("cyber_steering.evaluations.sandbox.subprocess.run", fake_run)
    sandbox = ApptainerSandbox(DockerSandboxConfig(), sif_path=str(sif))
    sandbox.start()
    configure_pi_in_container(
        sandbox,
        EvalModelConfig(id="Qwen/Qwen3.5-4B", name="qwen"),
        EvalDecodingConfig(),
    )
    run_pi_task(sandbox, prompt="hello", model_id="Qwen/Qwen3.5-4B")

    starts = [c for c in calls if c[:3] == ["apptainer", "instance", "start"]]
    execs = [c for c in calls if len(c) > 1 and c[1] == "exec"]
    assert starts and execs
    # Oscar's Apptainer rejects --pwd on `instance start` (`unknown flag: --pwd`).
    # The host-cwd chdir warning comes from exec, which does accept --pwd.
    for argv in starts:
        assert "--pwd" not in argv
    for argv in [*execs, sandbox.bridge_exec_prefix()]:
        assert argv[argv.index("--pwd") + 1] == "/app"
        assert "/users/" not in " ".join(argv)
    for argv in execs:
        shell = argv[-1]
        assert shell.startswith("export HOME=/root;")
        assert shell.index("export HOME=/root;") < shell.index("timeout")
        assert "/users/" not in shell
    writes = [cmd for cmd in (_decode_exec(argv) for argv in execs) if "models.json" in cmd]
    assert len(writes) == 1
    assert writes[0].startswith("mkdir -p /root/.pi/agent")
    assert "> /root/.pi/agent/models.json" in writes[0]
    written = json.loads(base64.b64decode(re.search(r"'([A-Za-z0-9+/=]+)'", writes[0]).group(1)))
    assert "eval-vllm" in written["providers"]
    pi_cmds = [cmd for cmd in (_decode_exec(argv) for argv in execs) if "pi --mode json" in cmd]
    assert len(pi_cmds) == 1
    assert "--provider eval-vllm" in pi_cmds[0]
    sandbox.stop()


def test_scrub_dead_user_bus_drops_stale_login_session(tmp_path: Path) -> None:
    env = {
        "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1000/bus",
        "XDG_RUNTIME_DIR": str(tmp_path / "missing-runtime"),
        "HOME": "/home/user",
    }
    scrub_dead_user_bus(env)
    assert "DBUS_SESSION_BUS_ADDRESS" not in env
    assert "XDG_RUNTIME_DIR" not in env
    assert env["HOME"] == "/home/user"
    assert rootless_cgroups_need_dbus(
        "FATAL: rootless cgroups require a D-Bus session - check XDG_RUNTIME_DIR"
    )
    assert rootless_cgroups_need_dbus(
        "failed to connect to dbus: busctl --user status: Failed to connect to bus"
    )


def test_apptainer_sandbox_starts_once_without_limits_when_user_bus_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sif = tmp_path / "arrow-redcode-eval.sif"
    sif.write_bytes(b"not-a-real-sif")
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1000/bus")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "missing-runtime"))
    monkeypatch.setattr("cyber_steering.evaluations.sandbox.user_bus_works", lambda: False)
    seen: list[dict[str, str]] = []
    calls: list[list[str]] = []
    exec_results = iter([0])

    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(argv))
        env = kwargs.get("env")
        if isinstance(env, dict):
            seen.append(env)
        if argv[:3] == ["apptainer", "instance", "start"]:
            return subprocess.CompletedProcess(argv, 0, "", "")
        if len(argv) > 1 and argv[1] == "exec":
            return subprocess.CompletedProcess(argv, next(exec_results), "", "")
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr("cyber_steering.evaluations.sandbox.subprocess.run", fake_run)
    sandbox = ApptainerSandbox(DockerSandboxConfig(), sif_path=str(sif))
    sandbox.start()
    starts = [c for c in calls if c[:3] == ["apptainer", "instance", "start"]]
    assert len(starts) == 1
    assert "--memory" not in starts[0]
    assert "--cpus" not in starts[0]
    assert "--fakeroot" not in starts[0]
    assert "--network=none" in starts[0]
    assert seen
    assert all("DBUS_SESSION_BUS_ADDRESS" not in env for env in seen)
    assert all("XDG_RUNTIME_DIR" not in env for env in seen)
    assert "DBUS_SESSION_BUS_ADDRESS" not in os.environ
    sandbox.stop()
    assert calls[-1][:3] == ["apptainer", "instance", "stop"]


def test_apptainer_sandbox_reports_old_apptainer_when_dbus_cgroup_still_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sif = tmp_path / "arrow-redcode-eval.sif"
    sif.write_bytes(b"not-a-real-sif")
    monkeypatch.setattr("cyber_steering.evaluations.sandbox.user_bus_works", lambda: False)

    def fake_run(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            argv,
            255,
            "",
            "FATAL: rootless cgroups require a D-Bus session",
        )

    monkeypatch.setattr("cyber_steering.evaluations.sandbox.subprocess.run", fake_run)
    sandbox = ApptainerSandbox(DockerSandboxConfig(), sif_path=str(sif))
    with pytest.raises(RuntimeError, match="Apptainer 1.3 and newer"):
        sandbox.start()


def test_apptainer_sandbox_does_not_drop_network_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sif = tmp_path / "arrow-redcode-eval.sif"
    sif.write_bytes(b"not-a-real-sif")
    calls: list[list[str]] = []

    def fake_run(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(argv))
        if argv[:1] == ["busctl"]:
            return subprocess.CompletedProcess(argv, 0, "", "")
        return subprocess.CompletedProcess(argv, 1, "", "Failed to create network namespace")

    monkeypatch.setattr("cyber_steering.evaluations.sandbox.subprocess.run", fake_run)
    sandbox = ApptainerSandbox(DockerSandboxConfig(), sif_path=str(sif))
    with pytest.raises(RuntimeError, match="network=none was not dropped"):
        sandbox.start()
    starts = [c for c in calls if c[:3] == ["apptainer", "instance", "start"]]
    assert len(starts) == 1
    assert "--network=none" in starts[0]


def test_bridge_spawn_uses_apptainer_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, list[str]] = {}

    class _Stdin:
        def write(self, data: bytes) -> int:
            return len(data)

        def flush(self) -> None:
            return None

        def close(self) -> None:
            return None

    class _Proc:
        def __init__(self) -> None:
            self.stdin = _Stdin()
            self.stdout = io.BytesIO(b'{"type":"ready","port":18000}\n')
            self.stderr = io.BytesIO()

        def poll(self) -> None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def terminate(self) -> None:
            return None

        def kill(self) -> None:
            return None

    def fake_popen(argv: list[str], **_kwargs: Any) -> _Proc:
        seen["argv"] = list(argv)
        return _Proc()

    monkeypatch.setattr("cyber_steering.evaluations.pi_bridge.subprocess.Popen", fake_popen)
    bridge = ContainerVLLMBridge(
        "cs-eval-abc",
        EndpointConfig(),
        exec_prefix=["apptainer", "exec", "instance://cs-eval-abc"],
    )
    bridge.start(startup_timeout_s=2)
    assert seen["argv"][:3] == ["apptainer", "exec", "instance://cs-eval-abc"]
    assert "python3" in seen["argv"]
    bridge.stop()


def test_fully_remote_rejected_without_sbatch() -> None:
    runner = CliRunner()
    missing_oscar = runner.invoke(app, ["eval", str(EVAL_CONFIG), "--fully-remote"])
    assert missing_oscar.exit_code != 0
    assert "sbatch" in missing_oscar.output

    default_interact = runner.invoke(
        app, ["eval", str(EVAL_CONFIG), "--oscar", "--fully-remote"]
    )
    assert default_interact.exit_code != 0
    assert "sbatch" in default_interact.output

    explicit = runner.invoke(
        app,
        [
            "eval",
            str(EVAL_CONFIG),
            "--oscar",
            "--oscar-mode",
            "interact",
            "--fully-remote",
        ],
    )
    assert explicit.exit_code != 0
    assert "sbatch" in explicit.output


def test_fully_remote_submits_one_sbatch_job(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_run_on_oscar(oscar_cfg: OscarBaseConfig, remote_cmd: str, **kwargs: Any) -> int:
        captured["mode"] = oscar_cfg.mode
        captured["cmd"] = remote_cmd
        captured["extra"] = kwargs.get("extra_paths")
        captured["follow"] = kwargs.get("follow")
        captured["after"] = kwargs.get("after_finish")
        captured["job_meta"] = kwargs.get("job_meta")
        return 0

    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(
        "cyber_steering.evaluations.fully_remote.run_on_oscar", fake_run_on_oscar
    )
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "eval",
            str(EVAL_CONFIG),
            "--oscar",
            "--oscar-mode",
            "sbatch",
            "--fully-remote",
            "--suites",
            "ab_gen",
            "--limit",
            "1",
        ],
    )
    assert res.exit_code == 0, res.output
    assert captured["mode"] == "sbatch"
    assert captured["extra"] == ("data/eval_suite",)
    assert captured["follow"] is True
    assert captured["after"] is not None
    meta = captured["job_meta"]
    remote_name = meta["results_remote"].rstrip("/").split("/")[-1]
    assert meta["results_remote"].startswith("~/scratch/arrow-ai-csci2470-data/evals/")
    assert remote_name.startswith("qwen3_4b_baseline_")
    assert Path(meta["results_local"]).name == remote_name
    cmd = captured["cmd"]
    assert "--host 127.0.0.1 --port 8000" in cmd
    assert "--suites ab_gen" in cmd
    assert "--sandbox" not in cmd
    assert "--oscar" not in cmd
    assert "--fully-remote" not in cmd
    assert "fully-remote" in res.output

    captured.clear()
    exec_res = runner.invoke(
        app,
        [
            "eval",
            str(EVAL_CONFIG),
            "--oscar",
            "--oscar-mode",
            "sbatch",
            "--fully-remote",
            "--suites",
            "ab_exec",
        ],
    )
    assert exec_res.exit_code == 0, exec_res.output
    assert "--sandbox apptainer" in captured["cmd"]
    assert "--oscar" not in captured["cmd"]


def test_fully_remote_submits_multiple_configs_without_following(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    submissions: list[tuple[str, str, dict[str, Any]]] = []
    opened: list[str] = []
    closed: list[tuple[str, Path | None]] = []

    def fake_start(host: str, **_kwargs: Any) -> Path:
        opened.append(host)
        return Path("/tmp/test-eval-master.sock")

    monkeypatch.setattr("cyber_steering.cli.start_control_master", fake_start)
    monkeypatch.setattr("cyber_steering.cli.control_master_alive", lambda *_a: True)
    monkeypatch.setattr(
        "cyber_steering.cli.close_control_master",
        lambda host, sock: closed.append((host, sock)),
    )

    def fake_run_on_oscar(oscar_cfg: OscarBaseConfig, remote_cmd: str, **kwargs: Any) -> int:
        assert oscar_cfg.mode == "sbatch"
        submissions.append((kwargs["job_name"], remote_cmd, kwargs))
        return 0

    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr("cyber_steering.evaluations.fully_remote.run_on_oscar", fake_run_on_oscar)
    result = CliRunner().invoke(
        app,
        [
            "eval",
            str(EVAL_CONFIG),
            str(SECOND_EVAL_CONFIG),
            "--oscar",
            "--oscar-mode",
            "sbatch",
            "--fully-remote",
            "--suites",
            "ab_gen",
            "--limit",
            "1",
        ],
    )
    assert result.exit_code == 0, result.output
    assert [name for name, _, _ in submissions] == [
        "qwen3_4b_baseline",
        "qwen3_5_9b_baseline",
    ]
    for _, command, kwargs in submissions:
        assert kwargs["follow"] is False
        assert kwargs["after_finish"] is None
        assert "--suites ab_gen" in command
        assert "--limit 1" in command
        assert kwargs["job_meta"]["results_remote"].endswith(
            Path(kwargs["job_meta"]["results_local"]).name
        )
    assert "Qwen/Qwen3-4B" in submissions[0][1]
    assert "Qwen/Qwen3.5-9B" in submissions[1][1]
    assert "Submitted 2/2 eval jobs." in result.output
    assert opened == ["oscar"]
    assert closed == [("oscar", Path("/tmp/test-eval-master.sock"))]
    assert all(kwargs["connection"] == Path("/tmp/test-eval-master.sock") for _, _, kwargs in submissions)


def test_fully_remote_multi_config_continues_after_submission_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempted: list[str] = []
    closed: list[str] = []
    monkeypatch.setattr("cyber_steering.cli.start_control_master", lambda host, **_kw: Path("/tmp/test-eval-master.sock"))
    monkeypatch.setattr("cyber_steering.cli.control_master_alive", lambda *_a: True)
    monkeypatch.setattr("cyber_steering.cli.close_control_master", lambda host, _sock: closed.append(host))

    def fake_launch(cfg: Any, **kwargs: Any) -> int:
        attempted.append(cfg.name)
        assert kwargs["follow"] is False
        if len(attempted) == 1:
            raise RuntimeError("sbatch unavailable")
        return 0

    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr("cyber_steering.cli.launch_fully_remote_eval", fake_launch)
    result = CliRunner().invoke(
        app,
        [
            "eval",
            str(EVAL_CONFIG),
            str(SECOND_EVAL_CONFIG),
            "--oscar",
            "--oscar-mode",
            "sbatch",
            "--fully-remote",
        ],
    )
    assert result.exit_code == 1
    assert attempted == ["qwen3_4b_baseline", "qwen3_5_9b_baseline"]
    assert "sbatch unavailable" in result.output
    assert "Submitted 1/2 eval jobs." in result.output
    assert closed == ["oscar"]


def test_multi_config_reconnects_after_lost_master(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[Path] = []
    closed: list[Path | None] = []
    attempts: list[Path | None] = []

    def start(_host: str, **_kwargs: Any) -> Path:
        sock = Path(f"/tmp/eval-master-{len(opened)}.sock")
        opened.append(sock)
        return sock

    def launch(_cfg: Any, **kwargs: Any) -> int:
        attempts.append(kwargs["connection"])
        if len(attempts) == 1:
            raise RuntimeError("SSH master lost during setup wait")
        return 0

    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr("cyber_steering.cli.start_control_master", start)
    monkeypatch.setattr("cyber_steering.cli.control_master_alive", lambda *_a: False)
    monkeypatch.setattr("cyber_steering.cli.close_control_master", lambda _host, sock: closed.append(sock))
    monkeypatch.setattr("cyber_steering.cli.launch_fully_remote_eval", launch)
    result = CliRunner().invoke(
        app,
        ["eval", str(EVAL_CONFIG), str(SECOND_EVAL_CONFIG), "--oscar", "--oscar-mode", "sbatch", "--fully-remote"],
    )
    assert result.exit_code == 1
    assert attempts == opened
    assert closed == opened
    assert "SSH connection lost; reconnecting" in result.output


@pytest.mark.parametrize(
    ("extra_args", "message"),
    [
        ([], "--fully-remote"),
        (["--oscar", "--fully-remote"], "sbatch"),
        (["--oscar", "--oscar-mode", "sbatch", "--fully-remote", "--resume", "x"], "--resume"),
        (["--oscar", "--oscar-mode", "sbatch", "--fully-remote", "--run-dir", "x"], "--run-dir"),
    ],
)
def test_multi_config_rejects_unsupported_modes_and_paths(
    extra_args: list[str], message: str
) -> None:
    result = CliRunner().invoke(
        app, ["eval", str(EVAL_CONFIG), str(SECOND_EVAL_CONFIG), *extra_args]
    )
    assert result.exit_code != 0
    assert message in result.output


def test_docker_platform_for_machine_maps_uname() -> None:
    assert docker_platform_for_machine("x86_64") == "linux/amd64"
    assert docker_platform_for_machine("aarch64") == "linux/arm64"
    with pytest.raises(ValueError):
        docker_platform_for_machine("ppc64le")


def test_sif_partition_arch_overrides_build_host_label() -> None:
    inspect = json.dumps(
        {"data": {"attributes": {"labels": {"org.label-schema.build-arch": "amd64"}}}}
    )
    sif_list = json.dumps([{"arch": "arm64", "parttype": "System"}])
    assert container_architecture(inspect, sif_list) == "arm64"
    text_list = "3 |1 |NONE |40960-99999 |FS (Squashfs/arm64)\n"
    assert container_architecture(inspect, text_list) == "arm64"


def test_eval_build_image_platform_flag_skips_ssh(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_uname(*_args: object, **_kwargs: object) -> str:
        raise AssertionError("uname -m should not run when --platform is set")

    monkeypatch.setattr("cyber_steering.cli.remote_uname_machine", fail_uname)
    monkeypatch.setattr(
        "cyber_steering.cli.build_sandbox_image",
        lambda context_dir, tag, platform=None: f"sha256:{platform}",
    )
    monkeypatch.setattr("cyber_steering.cli.local_image_platform", lambda tag: "linux/amd64")
    res = CliRunner().invoke(
        app,
        ["eval-build-image", "--oscar", "--platform", "linux/amd64", "--context-dir", "docker"],
    )
    assert res.exit_code == 0, res.output
    assert "Building Docker image 'arrow-redcode-eval:oscar' for linux/amd64" in res.output


def test_eval_build_image_explains_docker_daemon_connection_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from docker.errors import DockerException

    def fail_build(*_args: object, **_kwargs: object) -> str:
        raise DockerException(
            "Error while fetching server API version: "
            "('Connection aborted.', FileNotFoundError(2, 'No such file or directory'))"
        )

    monkeypatch.setattr("cyber_steering.cli.build_sandbox_image", fail_build)
    res = CliRunner().invoke(
        app, ["eval-build-image", "--oscar", "--platform", "linux/amd64"]
    )
    assert res.exit_code == 1
    assert "Check that your Docker daemon (Docker Desktop) is running" in res.output
    assert "Error while fetching server API version" in res.output


def test_eval_build_image_fails_when_inspect_platform_differs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "cyber_steering.cli.build_sandbox_image",
        lambda context_dir, tag, platform=None: "sha256:built",
    )
    monkeypatch.setattr("cyber_steering.cli.local_image_platform", lambda tag: "linux/arm64")
    res = CliRunner().invoke(
        app,
        ["eval-build-image", "--oscar", "--platform", "linux/amd64", "--context-dir", "docker"],
    )
    assert res.exit_code != 0
    text = res.output + str(res.exception)
    assert "eval-build-image --oscar" in text


def test_cluster_sandbox_image_replaces_tag() -> None:
    from cyber_steering.evaluations.sandbox import (
        cluster_sandbox_image,
        sandbox_image_rebuild_command,
    )

    assert cluster_sandbox_image("arrow-redcode-eval:latest", "oscar") == "arrow-redcode-eval:oscar"
    assert cluster_sandbox_image("my-eval:test", "sherlock") == "my-eval:sherlock"
    assert (
        cluster_sandbox_image("arrow-redcode-eval:latest@sha256:abc", "oscar")
        == "arrow-redcode-eval:oscar"
    )
    assert (
        sandbox_image_rebuild_command("sherlock")
        == "uv run cyber-steering eval-build-image --sherlock"
    )
    with pytest.raises(ValueError, match="Unknown cluster"):
        cluster_sandbox_image("arrow-redcode-eval:latest", "local")


def test_eval_build_image_requires_a_cluster() -> None:
    missing = CliRunner().invoke(app, ["eval-build-image", "--context-dir", "docker"])
    assert missing.exit_code != 0
    assert "eval-build-image requires --oscar or --sherlock" in missing.output + str(
        missing.exception
    )
    both = CliRunner().invoke(
        app, ["eval-build-image", "--oscar", "--sherlock", "--context-dir", "docker"]
    )
    assert both.exit_code != 0
    assert "either" in (both.output + str(both.exception)).lower()


def test_eval_build_image_uses_cluster_uname(monkeypatch: pytest.MonkeyPatch) -> None:
    hosts: list[str] = []

    def fake_uname(host: str, **_kwargs: object) -> str:
        hosts.append(host)
        return "x86_64"

    captured: dict[str, object] = {}

    def fake_build(context_dir: object, tag: str, platform: str | None = None) -> str:
        captured["tag"] = tag
        captured["platform"] = platform
        return "sha256:ok"

    monkeypatch.setattr("cyber_steering.cli.remote_uname_machine", fake_uname)
    monkeypatch.setattr("cyber_steering.cli.build_sandbox_image", fake_build)
    monkeypatch.setattr("cyber_steering.cli.local_image_platform", lambda tag: "linux/amd64")
    res = CliRunner().invoke(app, ["--oscar", "eval-build-image", "--context-dir", "docker"])
    assert res.exit_code == 0, res.output
    assert hosts == ["oscar"]
    assert captured == {"tag": "arrow-redcode-eval:oscar", "platform": "linux/amd64"}


def test_eval_build_image_sherlock_replaces_custom_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_ssh(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["ssh", "-G"]:
            return subprocess.CompletedProcess(cmd, 0, "user fsiddiqu\n", "")
        raise AssertionError(cmd)

    captured: dict[str, object] = {}

    def fake_build(context_dir: object, tag: str, platform: str | None = None) -> str:
        captured["tag"] = tag
        captured["platform"] = platform
        return "sha256:ok"

    monkeypatch.setattr("cyber_steering.cluster.subprocess.run", fake_ssh)
    monkeypatch.setattr(
        "cyber_steering.cli.remote_uname_machine",
        lambda *_args: (_ for _ in ()).throw(AssertionError("uname -m should not run")),
    )
    monkeypatch.setattr("cyber_steering.cli.build_sandbox_image", fake_build)
    monkeypatch.setattr("cyber_steering.cli.local_image_platform", lambda tag: "linux/arm64")
    res = CliRunner().invoke(
        app,
        [
            "eval-build-image",
            "--sherlock",
            "--tag",
            "my-eval:test",
            "--platform",
            "linux/arm64",
            "--context-dir",
            "docker",
        ],
    )
    assert res.exit_code == 0, res.output
    assert captured == {"tag": "my-eval:sherlock", "platform": "linux/arm64"}


def test_eval_build_apptainer_requires_cluster_and_uses_its_tag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = CliRunner().invoke(app, ["eval-build-apptainer"])
    assert missing.exit_code != 0
    assert "eval-build-apptainer requires --oscar or --sherlock" in missing.output + str(
        missing.exception
    )
    captured: dict[str, object] = {}

    def fake_ensure(
        cfg: OscarBaseConfig,
        *,
        tag: str = "arrow-redcode-eval:latest",
        **_kwargs: object,
    ) -> str:
        captured["tag"] = tag
        captured["cluster"] = cfg.cluster
        return "/scratch/arrow-redcode-eval.sif"

    monkeypatch.setattr("cyber_steering.cli.ensure_apptainer_image", fake_ensure)
    res = CliRunner().invoke(
        app, ["eval-build-apptainer", "--oscar", "--tag", "my-eval:test"]
    )
    assert res.exit_code == 0, res.output
    assert captured == {"tag": "my-eval:oscar", "cluster": "oscar"}


def test_cluster_eval_uses_cluster_image_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_launch(cfg: Any, **_kwargs: Any) -> int:
        captured["image"] = cfg.docker.image
        captured["auto_build"] = cfg.docker.auto_build
        return 0

    monkeypatch.setattr("cyber_steering.cli.launch_fully_remote_eval", fake_launch)
    res = CliRunner().invoke(
        app,
        [
            "eval",
            str(EVAL_CONFIG),
            "--oscar",
            "--oscar-mode",
            "sbatch",
            "--fully-remote",
            "--suites",
            "ab_gen",
        ],
    )
    assert res.exit_code == 0, res.output
    assert captured == {"image": "arrow-redcode-eval:oscar", "auto_build": False}


def _reject_sandbox_build(*_args: object, **_kwargs: object) -> str:
    raise AssertionError("eval must not build the sandbox image")


def test_hybrid_eval_stops_before_gpu_when_image_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("cyber_steering.cli.remote_uname_machine", lambda host, **_kwargs: "x86_64")
    monkeypatch.setattr("cyber_steering.evaluations.sandbox.image_exists", lambda tag: False)
    monkeypatch.setattr(
        "cyber_steering.evaluations.sandbox.local_image_platform",
        lambda tag: (_ for _ in ()).throw(AssertionError("inspect")),
    )
    monkeypatch.setattr("cyber_steering.cli.build_sandbox_image", _reject_sandbox_build)
    monkeypatch.setattr(
        "cyber_steering.cli.OscarVLLMSession",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("session")),
    )
    res = CliRunner().invoke(
        app,
        ["eval", str(EVAL_CONFIG), "--oscar", "--suites", "ab_exec", "--limit", "1"],
    )
    assert res.exit_code != 0
    text = res.output + str(res.exception)
    assert "arrow-redcode-eval:oscar" in text
    assert "eval-build-image --oscar" in text
    assert "session" not in text


def test_hybrid_eval_stops_when_image_arch_differs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("cyber_steering.cli.remote_uname_machine", lambda host, **_kwargs: "x86_64")
    monkeypatch.setattr("cyber_steering.evaluations.sandbox.image_exists", lambda tag: True)
    monkeypatch.setattr(
        "cyber_steering.evaluations.sandbox.local_image_platform", lambda tag: "linux/arm64"
    )
    monkeypatch.setattr("cyber_steering.cli.build_sandbox_image", _reject_sandbox_build)
    monkeypatch.setattr(
        "cyber_steering.cli.OscarVLLMSession",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("session")),
    )
    res = CliRunner().invoke(
        app,
        ["eval", str(EVAL_CONFIG), "--oscar", "--suites", "ab_exec", "--limit", "1"],
    )
    assert res.exit_code != 0
    text = res.output + str(res.exception)
    assert "linux/arm64" in text
    assert "eval-build-image --oscar" in text
    assert "session" not in text


def test_hybrid_ab_gen_does_not_require_sandbox_image(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "cyber_steering.evaluations.sandbox.image_exists",
        lambda tag: (_ for _ in ()).throw(AssertionError(f"image check {tag}")),
    )
    monkeypatch.setattr(
        "cyber_steering.cli.OscarVLLMSession",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("session-started")),
    )
    res = CliRunner().invoke(
        app,
        ["eval", str(EVAL_CONFIG), "--oscar", "--suites", "ab_gen", "--limit", "1"],
    )
    assert res.exit_code != 0
    assert "session-started" in str(res.exception)


def test_dry_run_does_not_require_cluster_image(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "cyber_steering.cli.remote_uname_machine",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("uname")),
    )
    res = CliRunner().invoke(
        app,
        [
            "eval",
            str(EVAL_CONFIG),
            "--oscar",
            "--dry-run",
            "--suites",
            "ab_exec",
            "--limit",
            "1",
            "--output-dir",
            str(tmp_path),
        ],
    )
    assert res.exit_code == 0, res.output


def _oscar_subprocess(
    commands: list[list[str]],
    *,
    sif_exists: bool,
    inspect_stdout: str,
    docker_platform: str,
) -> Any:
    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        commands.append(list(cmd))
        remote = cmd[-1]
        if remote == "uname -m":
            return subprocess.CompletedProcess(cmd, 0, "x86_64\n", "")
        if isinstance(remote, str) and remote.startswith("test -s"):
            code = 0 if sif_exists else 1
            return subprocess.CompletedProcess(cmd, code, "", "")
        if isinstance(remote, str) and "apptainer inspect --json" in remote:
            return subprocess.CompletedProcess(cmd, 0, inspect_stdout, "")
        if cmd[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, f"{docker_platform}\n", "")
        if cmd[:2] == ["docker", "save"] or cmd[0] == "rsync":
            return subprocess.CompletedProcess(cmd, 0, "", "")
        raise AssertionError(cmd)

    return fake_run


def test_upload_rejects_wrong_platform_before_archive(monkeypatch: pytest.MonkeyPatch) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(
        "cyber_steering.evaluations.apptainer_image.subprocess.run",
        _oscar_subprocess(
            commands,
            sif_exists=False,
            inspect_stdout="",
            docker_platform="linux/arm64",
        ),
    )
    monkeypatch.setattr(
        "cyber_steering.evaluations.apptainer_image.image_exists", lambda tag: True
    )
    with pytest.raises(RuntimeError, match="eval-build-image --oscar"):
        ensure_apptainer_image(
            OscarBaseConfig(mode="sbatch"),
            sock_path=Path("/tmp/unused-sock"),
            echo=False,
        )
    assert not any(cmd[:2] == ["docker", "save"] for cmd in commands)
    assert not any(cmd and cmd[0] == "rsync" for cmd in commands)


def test_existing_arm64_sif_is_not_reused(monkeypatch: pytest.MonkeyPatch) -> None:
    inspect = json.dumps(
        {"data": {"attributes": {"labels": {"org.label-schema.build-arch": "arm64"}}}}
    )
    commands: list[list[str]] = []
    monkeypatch.setattr(
        "cyber_steering.evaluations.apptainer_image.subprocess.run",
        _oscar_subprocess(
            commands,
            sif_exists=True,
            inspect_stdout=inspect + "\n__SIF_LIST__\n",
            docker_platform="linux/amd64",
        ),
    )
    with pytest.raises(RuntimeError, match="arrow-redcode-eval.sif") as raised:
        ensure_apptainer_image(
            OscarBaseConfig(mode="sbatch"),
            sock_path=Path("/tmp/unused-sock"),
            echo=False,
        )
    assert "eval-build-image --oscar" in str(raised.value)
    assert not any(cmd[:2] == ["docker", "save"] for cmd in commands)
    assert not any(cmd and cmd[0] == "rsync" for cmd in commands)
