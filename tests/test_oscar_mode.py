from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from cyber_steering.cli import app
from cyber_steering.eval_config import OscarConfig, load_eval_config
from cyber_steering.evaluations.oscar import (
    NODE_SENTINEL_PREFIX,
    REMOTE_PORT_SENTINEL_PREFIX,
    VLLM_EXIT_SENTINEL_PREFIX,
    OscarVLLMSession,
    build_compute_node_script,
    build_interact_command,
    build_vllm_command,
    load_session_state,
    parse_compute_node,
    parse_remote_port,
    parse_vllm_exit_code,
    save_session_state,
    stop_oscar_session,
)
from cyber_steering.evaluations.oscar_keeper import should_shutdown_idle

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_oscar_config_loaded_from_baseline_yaml() -> None:
    cfg = load_eval_config(REPO_ROOT / "configs" / "evals" / "qwen3_4b_baseline.yaml")
    assert cfg.oscar.host == "oscar"
    assert cfg.oscar.mode == "interact"
    assert cfg.oscar.partition == "gpu"
    assert cfg.oscar.gpus == 1
    assert cfg.oscar.walltime == "04:00:00"
    assert cfg.oscar.idle_shutdown_s == 300
    assert cfg.oscar.remote_project_dir == "~/arrow-ai-csci2470"
    assert cfg.oscar.remote_data_dir == "~/scratch/arrow-ai-csci2470-data"


def test_oscar_config_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        OscarConfig.model_validate({"host": "oscar", "bogus_field": 123})


def test_build_interact_command_with_and_without_feature() -> None:
    cfg_plain = OscarConfig(partition="gpu", gpus=1, cpus=4, memory="32g", walltime="02:00:00")
    cmd_plain = build_interact_command(cfg_plain)
    assert cmd_plain == "interact -q gpu -g 1 -n 4 -m 32g -t 02:00:00"

    cfg_feat = OscarConfig(
        partition="gpu",
        gpus=1,
        cpus=4,
        memory="32g",
        walltime="01:30:00",
        feature="a5000|geforce3090",
    )
    cmd_feat = build_interact_command(cfg_feat)
    assert cmd_feat == "interact -q gpu -g 1 -n 4 -m 32g -t 01:30:00 -f 'a5000|geforce3090'"


def test_build_vllm_and_compute_node_script() -> None:
    cfg = OscarConfig(
        remote_project_dir="~/arrow-ai-csci2470",
        remote_data_dir="~/scratch/arrow-ai-csci2470-data",
        remote_venv="~/arrow-ai-csci2470/.venv",
        module_loads=["cuda"],
        remote_port=8000,
        vllm_extra_args=["--enable-auto-tool-choice", "--tool-call-parser", "hermes"],
    )
    vllm_cmd = build_vllm_command("Qwen/Qwen3-4B", cfg)
    assert "vllm serve Qwen/Qwen3-4B" in vllm_cmd
    assert "--host 0.0.0.0" in vllm_cmd
    assert '--port "$CS_REMOTE_PORT"' in vllm_cmd
    assert "--port 8000" not in vllm_cmd
    assert REMOTE_PORT_SENTINEL_PREFIX in vllm_cmd
    assert "no free port on this GPU node from 8000 through 8049" in vllm_cmd
    assert "--enable-auto-tool-choice" in vllm_cmd

    script = build_compute_node_script("Qwen/Qwen3-4B", cfg)
    assert NODE_SENTINEL_PREFIX in script
    assert REMOTE_PORT_SENTINEL_PREFIX in script
    assert '--port "$CS_REMOTE_PORT"' in script
    assert "export HF_HOME=~/scratch/arrow-ai-csci2470-data/hf_cache" in script
    assert "module load cuda" in script
    assert "source ~/arrow-ai-csci2470/.venv/bin/activate" in script
    assert "vllm serve Qwen/Qwen3-4B" in script


def test_parse_compute_node_from_noisy_pty_output() -> None:
    noisy = (
        "\x1b[32msalloc: Granted job allocation 9912345\x1b[0m\r\n"
        f"{NODE_SENTINEL_PREFIX}gpu2104.oscar.ccv.brown.edu\r\n"
        "INFO: Starting vLLM API server...\r\n"
    )
    assert parse_compute_node(noisy) == "gpu2104.oscar.ccv.brown.edu"
    assert parse_compute_node("no sentinel yet") is None


def test_parse_remote_port_ignores_unexpanded_shell_echo() -> None:
    assert parse_remote_port(f"{REMOTE_PORT_SENTINEL_PREFIX}18021") == 18021
    assert parse_remote_port("no sentinel yet") is None
    assert parse_remote_port(f"{REMOTE_PORT_SENTINEL_PREFIX}") is None
    assert parse_remote_port(f"{REMOTE_PORT_SENTINEL_PREFIX}abc") is None
    echoed = f'echo "{REMOTE_PORT_SENTINEL_PREFIX}${{CS_REMOTE_PORT}}"'
    assert parse_remote_port(echoed) is None


def test_parse_vllm_exit_code_ignores_echoed_shell_var() -> None:
    echoed = f'vllm serve Qwen/Qwen3-4B; echo "{VLLM_EXIT_SENTINEL_PREFIX}$?"\n'
    assert parse_vllm_exit_code(echoed) is None
    assert parse_vllm_exit_code(f"{VLLM_EXIT_SENTINEL_PREFIX}\n") is None
    assert parse_vllm_exit_code(f"RuntimeError: boom\n{VLLM_EXIT_SENTINEL_PREFIX}1\n") == 1


def test_vllm_crash_fast_fails_and_auto_closes_oscar(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state_file = tmp_path / "oscar_session.json"
    log_file = tmp_path / "crash_vllm.log"
    stopped: list[bool] = []

    monkeypatch.setattr("cyber_steering.evaluations.oscar._get_served_models", lambda _url: [])
    monkeypatch.setattr(
        "cyber_steering.oscar_setup.require_ssh_alias",
        lambda _host, **_kwargs: None,
    )
    monkeypatch.setattr(
        "cyber_steering.evaluations.oscar.stop_oscar_session",
        lambda _path=None: stopped.append(True) or True,
    )
    monkeypatch.setattr(
        "cyber_steering.evaluations.oscar.subprocess.run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, "", ""),
    )

    class FakeCrashKeeper:
        def __init__(self, _cmd: list[str], **_kw: Any) -> None:
            log_file.write_text(
                f"RuntimeError: CUDA driver too old\n{VLLM_EXIT_SENTINEL_PREFIX}1\n",
                encoding="utf-8",
            )

        def poll(self) -> int | None:
            return None

    monkeypatch.setattr("cyber_steering.evaluations.oscar.subprocess.Popen", FakeCrashKeeper)

    cfg = OscarConfig(startup_timeout_s=600)
    with pytest.raises(RuntimeError, match="automatically closed"):
        OscarVLLMSession(
            cfg, model_id="Qwen/Qwen3-4B", log_path=log_file, state_path=state_file
        ).start()
    assert stopped == [True]


def test_warm_reuse_skips_ssh_and_tails_existing_log(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state_file = tmp_path / "oscar_session.json"
    log_file = tmp_path / "warm_vllm.log"
    log_file.write_text("INFO: Uvicorn running on http://0.0.0.0:8000\nINFO: POST /v1/chat\n")

    save_session_state(
        state_file,
        {
            "host": "oscar",
            "model_id": "Qwen/Qwen3-4B",
            "local_port": 8000,
            "remote_port": 8000,
            "compute_node": "gpu2104",
            "sock_path": str(tmp_path / "ctrl.sock"),
            "log_path": str(log_file),
            "keeper_pid": os.getpid(),
            "idle_shutdown_s": 300,
            "last_active_ts": time.time(),
            "active_eval_pid": None,
        },
    )

    ssh_called = False

    def fail_if_ssh(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal ssh_called
        ssh_called = True
        raise AssertionError("SSH should not be called when reusing a warm server")

    monkeypatch.setattr("cyber_steering.evaluations.oscar.subprocess.run", fail_if_ssh)
    monkeypatch.setattr(
        "cyber_steering.evaluations.oscar._get_served_models",
        lambda _url: ["Qwen/Qwen3-4B"],
    )

    cfg = OscarConfig(idle_shutdown_s=300)
    with OscarVLLMSession(cfg, model_id="Qwen/Qwen3-4B", state_path=state_file) as session:
        assert session.reused is True
        assert session.compute_node == "gpu2104"
        assert session.base_url == "http://127.0.0.1:8000/v1"
        state_during = load_session_state(state_file)
        assert state_during is not None
        assert state_during["active_eval_pid"] == os.getpid()
        assert any("POST /v1/chat" in line for line in session.recent_logs())

    assert ssh_called is False
    # After exit with idle_shutdown_s=300, active_eval_pid is cleared and state remains warm
    state_after = load_session_state(state_file)
    assert state_after is not None
    assert state_after["active_eval_pid"] is None
    assert state_after["last_active_ts"] > 0


def test_model_mismatch_stops_old_session_and_starts_fresh(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state_file = tmp_path / "oscar_session.json"
    log_file = tmp_path / "new_vllm.log"
    save_session_state(
        state_file,
        {
            "host": "oscar",
            "model_id": "Qwen/Old-Model",
            "local_port": 8000,
            "remote_port": 8000,
            "compute_node": "gpu1999",
            "sock_path": str(tmp_path / "old.sock"),
            "log_path": str(tmp_path / "old.log"),
            "keeper_pid": 999999,
            "idle_shutdown_s": 300,
            "last_active_ts": time.time(),
            "active_eval_pid": None,
        },
    )

    events: list[str] = []
    probe_calls = {"n": 0}

    def fake_get_models(_url: str) -> list[str]:
        probe_calls["n"] += 1
        # First probe sees mismatched old model; after keeper starts, sees new model
        if probe_calls["n"] == 1:
            return ["Qwen/Old-Model"]
        return ["Qwen/Qwen3-4B"]

    def fake_stop(path: Path | None = None, **_kwargs: Any) -> bool:
        events.append("stopped_old")
        if path and path.exists():
            path.unlink()
        return True

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "-O" in cmd and "check" in cmd:
            return subprocess.CompletedProcess(cmd, returncode=255, stdout="", stderr="")
        if "-M" in cmd:
            events.append("control_master_started")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    class FakeKeeperPopen:
        def __init__(self, cmd: list[str], **_kwargs: Any) -> None:
            events.append("keeper_spawned")
            self.pid = 424242
            # Simulate keeper writing startup output + updating state file with compute_node
            log_file.write_text(
                f"{NODE_SENTINEL_PREFIX}gpu2104\nINFO: Uvicorn running on http://0.0.0.0:8000\n",
                encoding="utf-8",
            )
            cur = load_session_state(state_file) or {}
            cur["compute_node"] = "gpu2104"
            cur["keeper_pid"] = self.pid
            save_session_state(state_file, cur)

        def poll(self) -> int | None:
            return None

    monkeypatch.setattr("cyber_steering.evaluations.oscar._get_served_models", fake_get_models)
    monkeypatch.setattr("cyber_steering.evaluations.oscar.stop_oscar_session", fake_stop)
    monkeypatch.setattr("cyber_steering.evaluations.oscar.subprocess.run", fake_run)
    monkeypatch.setattr("cyber_steering.evaluations.oscar.subprocess.Popen", FakeKeeperPopen)
    monkeypatch.setattr(
        "cyber_steering.oscar_setup.require_ssh_alias",
        lambda _host, **_kwargs: None,
    )

    # idle_shutdown_s=0 should also trigger immediate stop on exit
    cfg = OscarConfig(idle_shutdown_s=0)
    with OscarVLLMSession(
        cfg, model_id="Qwen/Qwen3-4B", log_path=log_file, state_path=state_file
    ) as session:
        assert session.reused is False
        assert session.compute_node == "gpu2104"
        assert any("Uvicorn running" in line for line in session.recent_logs())

    assert events == ["stopped_old", "control_master_started", "keeper_spawned", "stopped_old"]


def test_keeper_idle_watchdog_decision() -> None:
    now = 1000.0
    # Never shut down while an active eval PID is alive
    assert (
        should_shutdown_idle(
            state={"active_eval_pid": os.getpid(), "last_active_ts": 0.0, "idle_shutdown_s": 300},
            now=now,
        )
        is False
    )
    # Not yet expired (100s < 300s)
    assert (
        should_shutdown_idle(
            state={"active_eval_pid": None, "last_active_ts": 900.0, "idle_shutdown_s": 300},
            now=now,
        )
        is False
    )
    # Expired (305s >= 300s)
    assert (
        should_shutdown_idle(
            state={"active_eval_pid": None, "last_active_ts": 695.0, "idle_shutdown_s": 300},
            now=now,
        )
        is True
    )


def test_stop_oscar_session_cleans_state_and_socket(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state_file = tmp_path / "oscar_session.json"
    sock = tmp_path / "ctrl.sock"
    sock.write_text("", encoding="utf-8")
    save_session_state(
        state_file,
        {
            "host": "oscar",
            "model_id": "Qwen/Qwen3-4B",
            "local_port": 8000,
            "remote_port": 8000,
            "compute_node": "gpu2104",
            "sock_path": str(sock),
            "tunnel_spec": "8000:gpu2104:8000",
            "keeper_pid": 99999999,  # non-existent PID
        },
    )
    ssh_cmds: list[list[str]] = []
    monkeypatch.setattr(
        "cyber_steering.evaluations.oscar.subprocess.run",
        lambda cmd, **_kw: ssh_cmds.append(list(cmd))
        or subprocess.CompletedProcess(cmd, 0, "", ""),
    )
    stopped = stop_oscar_session(state_file)
    assert stopped is True
    assert not state_file.exists()
    assert any("-O" in c and "exit" in c for c in ssh_cmds)


def test_reuses_existing_user_ssh_master_without_killing_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state_file = tmp_path / "oscar_session.json"
    ssh_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        ssh_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr("cyber_steering.evaluations.oscar.subprocess.run", fake_run)
    monkeypatch.setattr(
        "cyber_steering.oscar_setup.require_ssh_alias",
        lambda _host, **_kwargs: None,
    )
    session = OscarVLLMSession(OscarConfig(), model_id="Qwen/Qwen3-4B", state_path=state_file)
    assert session._start_control_master() is None
    assert any(c == ["ssh", "-O", "check", "oscar"] for c in ssh_cmds)
    assert not any("-M" in c for c in ssh_cmds)

    # Stopping a session that reused user's SSH master cancels the tunnel but does NOT -O exit
    save_session_state(
        state_file,
        {
            "host": "oscar",
            "sock_path": None,
            "tunnel_spec": "8000:gpu2104:8000",
            "keeper_pid": 99999999,
        },
    )
    ssh_cmds.clear()
    assert stop_oscar_session(state_file) is True
    assert any(c == ["ssh", "-O", "cancel", "-L", "8000:gpu2104:8000", "oscar"] for c in ssh_cmds)
    assert not any("exit" in c for c in ssh_cmds)


def test_cli_eval_oscar_flags_and_stop_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    entered: dict[str, Any] = {}

    class FakeOscarSession:
        def __init__(self, oscar_cfg: OscarConfig, *, model_id: str, **_kwargs: Any) -> None:
            entered["host"] = oscar_cfg.host
            entered["walltime"] = oscar_cfg.walltime
            entered["feature"] = oscar_cfg.feature
            entered["idle_shutdown_s"] = oscar_cfg.idle_shutdown_s
            entered["model_id"] = model_id
            self.base_url = "http://localhost:8123/v1"

        def __enter__(self) -> FakeOscarSession:
            entered["entered"] = True
            return self

        def __exit__(self, *_args: Any) -> None:
            entered["exited"] = True

        def recent_logs(self, n: int = 6) -> list[str]:
            return ["INFO: vLLM ready"]

    def fake_run_eval_suite(cfg: Any, **_kwargs: Any) -> tuple[dict[str, Any], Path]:
        entered["eval_base_url"] = cfg.endpoint.base_url
        entered["image"] = cfg.docker.image
        entered["auto_build"] = cfg.docker.auto_build
        return {}, tmp_path

    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr("cyber_steering.cli.remote_uname_machine", lambda host, **_kwargs: "x86_64")
    monkeypatch.setattr("cyber_steering.evaluations.sandbox.image_exists", lambda tag: True)
    monkeypatch.setattr(
        "cyber_steering.evaluations.sandbox.local_image_platform", lambda tag: "linux/amd64"
    )
    monkeypatch.setattr("cyber_steering.cli.OscarVLLMSession", FakeOscarSession)
    monkeypatch.setattr("cyber_steering.cli.run_eval_suite", fake_run_eval_suite)
    monkeypatch.setattr("cyber_steering.cli.stop_all_oscar_sessions", lambda **_kw: [8000])

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "eval",
            "configs/evals/qwen3_4b_baseline.yaml",
            "--oscar",
            "--oscar-host",
            "oscar-campus",
            "--oscar-time",
            "01:30:00",
            "--oscar-feature",
            "a5000",
            "--no-keep-alive",
            "--limit",
            "1",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "oscar" in res.output
    assert "Containers" in res.output
    assert "01:30:00" in res.output
    assert "a5000" in res.output
    assert entered["entered"] is True
    assert entered["exited"] is True
    assert entered["host"] == "oscar-campus"
    assert entered["walltime"] == "01:30:00"
    assert entered["feature"] == "a5000"
    assert entered["idle_shutdown_s"] == 0
    assert entered["eval_base_url"] == "http://localhost:8123/v1"
    assert entered["image"] == "arrow-redcode-eval:oscar"
    assert entered["auto_build"] is False

    stop_res = runner.invoke(app, ["eval-oscar-stop"])
    assert stop_res.exit_code == 0, stop_res.output
    assert "Stopped" in stop_res.output


def test_eval_oscar_sbatch_config_and_cli_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = OscarConfig(mode="sbatch")
    assert cfg.mode == "sbatch"

    captured: dict[str, Any] = {}

    class FakeOscarSession:
        def __init__(self, oscar_cfg: OscarConfig, *, model_id: str, **_kwargs: Any) -> None:
            captured["mode"] = oscar_cfg.mode
            captured["model_id"] = model_id
            self.base_url = "http://127.0.0.1:8000/v1"

        def __enter__(self) -> FakeOscarSession:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def recent_logs(self, n: int = 6) -> list[str]:
            return []

    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr("cyber_steering.cli.remote_uname_machine", lambda host, **_kwargs: "x86_64")
    monkeypatch.setattr("cyber_steering.evaluations.sandbox.image_exists", lambda tag: True)
    monkeypatch.setattr(
        "cyber_steering.evaluations.sandbox.local_image_platform", lambda tag: "linux/amd64"
    )
    monkeypatch.setattr("cyber_steering.cli.OscarVLLMSession", FakeOscarSession)
    monkeypatch.setattr("cyber_steering.cli.run_eval_suite", lambda *_a, **_kw: ({}, tmp_path))

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "eval",
            "configs/evals/qwen3_4b_baseline.yaml",
            "--oscar",
            "--oscar-mode",
            "sbatch",
            "--limit",
            "1",
        ],
    )
    assert res.exit_code == 0, res.output
    assert captured["mode"] == "sbatch"
    assert "oscar (sbatch)" in res.output


def test_build_sbatch_vllm_command_emits_node_and_exit_sentinels() -> None:
    from cyber_steering.evaluations.oscar import (
        NODE_SENTINEL_PREFIX,
        VLLM_EXIT_SENTINEL_PREFIX,
        build_sbatch_vllm_command,
    )

    cmd = build_sbatch_vllm_command("Qwen/Qwen3.5-4B", OscarConfig(mode="sbatch"))
    assert NODE_SENTINEL_PREFIX in cmd
    assert REMOTE_PORT_SENTINEL_PREFIX in cmd
    assert "vllm serve Qwen/Qwen3.5-4B" in cmd
    assert '--port "$CS_REMOTE_PORT"' in cmd
    assert "--port 8000" not in cmd
    assert VLLM_EXIT_SENTINEL_PREFIX in cmd
    assert "set +e\n" in cmd
    assert cmd.index("set +e") < cmd.index("CS_REMOTE_PORT=$(")
    assert cmd.index("vllm serve") < cmd.index(f'echo "{VLLM_EXIT_SENTINEL_PREFIX}$rc"')


def test_oscar_session_sbatch_submits_and_persists_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state_file = tmp_path / "oscar_session.json"
    log_file = tmp_path / "vllm.log"
    submit_calls: list[dict[str, Any]] = []
    probe_count = {"n": 0}

    def fake_submit(cfg: Any, remote_cmd: str, **kwargs: Any) -> dict[str, Any]:
        submit_calls.append({"cfg": cfg, "remote_cmd": remote_cmd, **kwargs})
        return {
            "job_id": "987654",
            "job_name": kwargs["job_name"],
            "host": cfg.host,
            "log_path": "~/scratch/arrow-ai-csci2470-data/logs/vllm-987654.log",
            "submitted_at": 1.0,
        }

    def fake_get_models(_url: str, **_kw: Any) -> list[str]:
        probe_count["n"] += 1
        return [] if probe_count["n"] == 1 else ["Qwen/Qwen3-4B"]

    class FakeKeeper:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.pid = 515151
            cur = load_session_state(state_file) or {}
            cur["keeper_pid"] = self.pid
            cur["compute_node"] = "gpu2605.oscar.ccv.brown.edu"
            save_session_state(state_file, cur)

        def poll(self) -> None:
            return None

    monkeypatch.setattr("cyber_steering.evaluations.oscar.submit_sbatch_on_oscar", fake_submit)
    monkeypatch.setattr("cyber_steering.evaluations.oscar._get_served_models", fake_get_models)
    monkeypatch.setattr("cyber_steering.evaluations.oscar.subprocess.Popen", FakeKeeper)
    monkeypatch.setattr(OscarVLLMSession, "_start_control_master", lambda self: None)

    cfg = OscarConfig(mode="sbatch", idle_shutdown_s=300)
    with OscarVLLMSession(
        cfg,
        model_id="Qwen/Qwen3-4B",
        log_path=log_file,
        state_path=state_file,
        echo_startup=False,
    ) as session:
        assert session.compute_node == "gpu2605.oscar.ccv.brown.edu"
        st = load_session_state(state_file)
        assert st is not None
        assert st["mode"] == "sbatch"
        assert st["slurm_job_id"] == "987654"
        assert st["remote_log_path"].endswith("vllm-987654.log")

    assert len(submit_calls) == 1
    assert submit_calls[0]["sync"] is False


def test_stop_oscar_session_cancels_slurm_job_when_keeper_dead(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state_file = tmp_path / "oscar_session.json"
    ssh_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        ssh_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr("cyber_steering.evaluations.oscar.subprocess.run", fake_run)
    save_session_state(
        state_file,
        {
            "mode": "sbatch",
            "host": "oscar",
            "sock_path": None,
            "slurm_job_id": "445566",
            "keeper_pid": 99999999,
        },
    )
    assert stop_oscar_session(state_file) is True
    assert not state_file.exists()
    assert any(cmd == ["ssh", "oscar", "scancel 445566"] for cmd in ssh_cmds)


def test_endpoint_gate_waits_for_probed_port(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from cyber_steering.evaluations.oscar_keeper import _EndpointGate

    state_file = tmp_path / "oscar_session.json"
    log_file = tmp_path / "vllm.log"
    save_session_state(state_file, {"remote_port": 8000, "compute_node": None})
    opened: list[dict[str, Any]] = []

    class FakeBridge:
        def __init__(self, **kwargs: Any) -> None:
            opened.append(kwargs)

    monkeypatch.setattr(
        "cyber_steering.evaluations.oscar_keeper._LocalSSHStdioBridge",
        FakeBridge,
    )
    gate = _EndpointGate(
        state_path=state_file,
        log_path=log_file,
        local_port=18001,
        ssh_ctl=["ssh"],
        host="oscar",
    )
    gate.observe(f"{NODE_SENTINEL_PREFIX}gpu2605.oscar.ccv.brown.edu")
    assert gate.bridge is None
    assert opened == []
    assert load_session_state(state_file)["remote_port"] == 8000

    gate.observe(f"{REMOTE_PORT_SENTINEL_PREFIX}18021")
    assert gate.bridge is not None
    assert len(opened) == 1
    assert opened[0]["node"] == "gpu2605.oscar.ccv.brown.edu"
    assert opened[0]["remote_port"] == 18021
    assert load_session_state(state_file)["remote_port"] == 18021
    assert load_session_state(state_file)["compute_node"] == "gpu2605.oscar.ccv.brown.edu"


def test_keeper_sbatch_lifecycle_tails_log_opens_bridge_and_scancels(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import io
    import threading

    from cyber_steering.evaluations.oscar import NODE_SENTINEL_PREFIX, REMOTE_PORT_SENTINEL_PREFIX
    from cyber_steering.evaluations.oscar_keeper import _run_sbatch_lifecycle

    state_file = tmp_path / "oscar_session.json"
    log_file = tmp_path / "vllm.log"
    save_session_state(
        state_file,
        {
            "mode": "sbatch",
            "host": "oscar",
            "slurm_job_id": "778899",
            "remote_log_path": "/tmp/vllm-778899.log",
            "local_port": 18001,
            "remote_port": 8000,
            "active_eval_pid": os.getpid(),
            "idle_shutdown_s": 300,
            "last_active_ts": 0.0,
        },
    )

    states = iter([("PENDING", "Resources"), ("RUNNING", "gpu2605"), ("RUNNING", "gpu2605")])
    monkeypatch.setattr(
        "cyber_steering.evaluations.oscar_keeper.get_oscar_job_state",
        lambda *_a, **_kw: next(states, ("RUNNING", "gpu2605")),
    )

    opened_bridges: list[dict[str, Any]] = []

    class FakeBridge:
        def __init__(self, **kwargs: Any) -> None:
            opened_bridges.append(kwargs)
            # Trigger clean idle shutdown right after bridge opens
            cur = load_session_state(state_file) or {}
            cur["active_eval_pid"] = None
            cur["idle_shutdown_s"] = 0
            save_session_state(state_file, cur)

        def close(self) -> None:
            opened_bridges[-1]["closed"] = True

    class FakeTailPopen:
        def __init__(self, cmd: list[str], **_kw: Any) -> None:
            self.cmd = cmd
            self.stdout = io.BytesIO(
                (
                    f"{NODE_SENTINEL_PREFIX}gpu2605.oscar.ccv.brown.edu\n"
                    f"{REMOTE_PORT_SENTINEL_PREFIX}18021\n"
                    "INFO: Application startup complete.\n"
                ).encode()
            )
            self._rc: int | None = None

        def poll(self) -> int | None:
            return self._rc

        def terminate(self) -> None:
            self._rc = 0

        def wait(self, timeout: float | None = None) -> int:
            self._rc = 0
            return 0

        def kill(self) -> None:
            self._rc = -9

    run_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        run_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr("cyber_steering.evaluations.oscar_keeper._LocalSSHStdioBridge", FakeBridge)
    monkeypatch.setattr("cyber_steering.evaluations.oscar_keeper.subprocess.Popen", FakeTailPopen)
    monkeypatch.setattr("cyber_steering.evaluations.oscar_keeper.subprocess.run", fake_run)

    bridge = _run_sbatch_lifecycle(
        state=load_session_state(state_file) or {},
        state_path=state_file,
        log_path=log_file,
        ssh_ctl=["ssh"],
        host="oscar",
        sock_path=None,
        local_port=18001,
        stop_event=threading.Event(),
        poll_interval_s=0.01,
    )
    assert bridge is not None
    assert len(opened_bridges) == 1
    assert opened_bridges[0]["node"] == "gpu2605.oscar.ccv.brown.edu"
    assert opened_bridges[0]["remote_port"] == 18021
    final_state = load_session_state(state_file)
    assert final_state is not None
    assert final_state["compute_node"] == "gpu2605.oscar.ccv.brown.edu"
    assert final_state["remote_port"] == 18021
    log_text = log_file.read_text(encoding="utf-8")
    assert "PENDING (Resources)" in log_text
    assert "Application startup complete." in log_text
    assert any(cmd == ["ssh", "oscar", "scancel 778899"] for cmd in run_cmds)


def test_parallel_different_models_get_distinct_ports_without_killing_each_other(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sessions_dir = tmp_path / "sessions"
    served_by_url: dict[str, list[str]] = {}
    stopped_paths: list[Path] = []

    def fake_get_models(url: str, **_kw: Any) -> list[str]:
        return served_by_url.get(url, [])

    def fake_submit(cfg: Any, remote_cmd: str, **kwargs: Any) -> dict[str, Any]:
        return {
            "job_id": "111222",
            "job_name": kwargs["job_name"],
            "host": cfg.host,
            "log_path": "/tmp/vllm-111222.log",
            "submitted_at": 1.0,
        }

    class FakeKeeper:
        def __init__(self, cmd: list[str], **_kw: Any) -> None:
            st_path = Path(cmd[-1])
            st = load_session_state(st_path) or {}
            st["keeper_pid"] = os.getpid()
            st["compute_node"] = f"gpu-{st['local_port']}.oscar.ccv.brown.edu"
            save_session_state(st_path, st)
            url = f"http://127.0.0.1:{st['local_port']}/v1"
            served_by_url[url] = [str(st["model_id"])]

        def poll(self) -> None:
            return None

    real_stop = stop_oscar_session

    def spy_stop(p: Path | None = None) -> bool:
        if p is not None:
            stopped_paths.append(p)
        return real_stop(p)

    monkeypatch.setattr("cyber_steering.evaluations.oscar._get_served_models", fake_get_models)
    monkeypatch.setattr("cyber_steering.evaluations.oscar.submit_sbatch_on_oscar", fake_submit)
    monkeypatch.setattr("cyber_steering.evaluations.oscar.subprocess.Popen", FakeKeeper)
    monkeypatch.setattr("cyber_steering.evaluations.oscar._is_port_bindable", lambda _p: True)
    monkeypatch.setattr("cyber_steering.evaluations.oscar.stop_oscar_session", spy_stop)
    monkeypatch.setattr(OscarVLLMSession, "_start_control_master", lambda self: None)

    s1 = OscarVLLMSession(
        OscarConfig(mode="sbatch", local_port=8000, idle_shutdown_s=300),
        model_id="Qwen/Qwen3.5-4B",
        log_path=tmp_path / "m1.log",
        sessions_dir=sessions_dir,
        echo_startup=False,
    )
    s2 = OscarVLLMSession(
        OscarConfig(mode="interact", local_port=8000, idle_shutdown_s=300),
        model_id="Qwen/Qwen3.5-9B",
        log_path=tmp_path / "m2.log",
        sessions_dir=sessions_dir,
        echo_startup=False,
    )

    s1.start()
    s2.start()

    assert s1.local_port == 8000
    assert s2.local_port == 8001
    assert s1.base_url == "http://127.0.0.1:8000/v1"
    assert s2.base_url == "http://127.0.0.1:8001/v1"
    assert (sessions_dir / "8000.json").exists()
    assert (sessions_dir / "8001.json").exists()
    assert stopped_paths == []

    s1.stop()
    s2.stop()


def test_parallel_same_model_shares_port_and_respects_other_alive_pid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sessions_dir = tmp_path / "sessions"
    sf = sessions_dir / "8000.json"
    other_pid = os.getppid()  # guaranteed alive, distinct from os.getpid()
    save_session_state(
        sf,
        {
            "mode": "sbatch",
            "host": "oscar",
            "model_id": "Qwen/Qwen3.5-4B",
            "local_port": 8000,
            "remote_port": 8000,
            "compute_node": "gpu2605.oscar.ccv.brown.edu",
            "keeper_pid": os.getpid(),
            "active_eval_pid": other_pid,
            "active_eval_pids": [other_pid],
            "idle_shutdown_s": 300,
            "last_active_ts": 100.0,
        },
    )

    stopped_called = {"n": 0}
    monkeypatch.setattr(
        "cyber_steering.evaluations.oscar._get_served_models",
        lambda url, **_kw: ["Qwen/Qwen3.5-4B"] if url == "http://127.0.0.1:8000/v1" else [],
    )
    monkeypatch.setattr(
        "cyber_steering.evaluations.oscar.stop_oscar_session",
        lambda *_a, **_kw: stopped_called.__setitem__("n", stopped_called["n"] + 1) or True,
    )

    # Even with idle_shutdown_s=0 (--no-keep-alive), detaching must NOT kill other_pid's server
    session = OscarVLLMSession(
        OscarConfig(mode="sbatch", local_port=8000, idle_shutdown_s=0),
        model_id="Qwen/Qwen3.5-4B",
        sessions_dir=sessions_dir,
        echo_startup=False,
    )
    with session:
        assert session.reused is True
        assert session.local_port == 8000
        during = load_session_state(sf)
        assert during is not None
        assert set(during["active_eval_pids"]) == {other_pid, os.getpid()}

    assert stopped_called["n"] == 0
    after = load_session_state(sf)
    assert after is not None
    assert after["active_eval_pids"] == [other_pid]


def test_should_shutdown_idle_supports_multi_pid_list() -> None:
    # One dead PID + one alive PID -> stay warm
    assert (
        should_shutdown_idle(
            state={
                "active_eval_pids": [99999999, os.getpid()],
                "last_active_ts": 0.0,
                "idle_shutdown_s": 300,
            },
            now=10_000.0,
        )
        is False
    )
    # All PIDs dead + idle window elapsed -> shut down
    assert (
        should_shutdown_idle(
            state={
                "active_eval_pids": [99999998, 99999999],
                "last_active_ts": 100.0,
                "idle_shutdown_s": 300,
            },
            now=500.0,
        )
        is True
    )


def test_stop_all_oscar_sessions_single_port_and_all(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from cyber_steering.evaluations.oscar import stop_all_oscar_sessions

    sessions_dir = tmp_path / "sessions"
    for port in (8000, 8001):
        save_session_state(
            sessions_dir / f"{port}.json",
            {
                "mode": "sbatch",
                "host": "oscar",
                "local_port": port,
                "slurm_job_id": str(100000 + port),
                "keeper_pid": 99999999,
            },
        )

    scancels: list[list[str]] = []
    def fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        scancels.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr("cyber_steering.evaluations.oscar.subprocess.run", fake_run)

    # Stop only port 8001 -> port 8000 stays untouched
    stopped_one = stop_all_oscar_sessions(sessions_dir, port=8001)
    assert stopped_one == [8001]
    assert (sessions_dir / "8000.json").exists()
    assert not (sessions_dir / "8001.json").exists()

    # Stop all remaining -> stops 8000
    stopped_rest = stop_all_oscar_sessions(sessions_dir)
    assert stopped_rest == [8000]
    assert not (sessions_dir / "8000.json").exists()
    assert any("scancel 108001" in " ".join(c) for c in scancels)
    assert any("scancel 108000" in " ".join(c) for c in scancels)


def test_cli_sync_to_cluster_and_sync_to_computer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "docker").mkdir()
    (tmp_path / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    commands: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        commands.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr("cyber_steering.oscar.subprocess.run", fake_run)
    monkeypatch.setattr(
        "cyber_steering.oscar.start_control_master", lambda *_a, **_kw: Path("/tmp/fake.sock")
    )
    closed: list[tuple[str, Path | None]] = []
    monkeypatch.setattr(
        "cyber_steering.oscar.close_control_master",
        lambda host, sock, **_kw: closed.append((host, sock)),
    )

    runner = CliRunner()

    # 1. sync-to-cluster (defaults to Oscar)
    res_up = runner.invoke(app, ["sync-to-cluster"])
    assert res_up.exit_code == 0, res_up.output
    rsync_up = [c for c in commands if c[0] == "rsync"]
    assert len(rsync_up) == 1
    assert "src" in rsync_up[0]
    assert "scripts" in rsync_up[0]
    assert "docker" in rsync_up[0]
    assert "pyproject.toml" in rsync_up[0]
    assert rsync_up[0][-1] == "oscar:~/arrow-ai-csci2470/"
    assert closed[-1] == ("oscar", Path("/tmp/fake.sock"))

    # 2. sync-to-computer (pulls code AND logs, supports --dry-run)
    commands.clear()
    res_down = runner.invoke(app, ["sync-to-computer", "--dry-run"])
    assert res_down.exit_code == 0, res_down.output
    rsync_down = [c for c in commands if c[0] == "rsync"]
    assert len(rsync_down) == 2
    code_cmd, logs_cmd = rsync_down
    assert "-n" in code_cmd and "--itemize-changes" in code_cmd
    assert "/src/**" in code_cmd
    assert "/scripts/**" in code_cmd
    assert "/docker/**" in code_cmd
    assert code_cmd[-2] == "oscar:~/arrow-ai-csci2470/"
    assert code_cmd[-1] == f"{tmp_path}/"
    assert "-n" in logs_cmd and "--itemize-changes" in logs_cmd
    assert logs_cmd[-2] == "oscar:~/scratch/arrow-ai-csci2470-data/logs/"
    assert logs_cmd[-1] == f"{tmp_path / 'outputs' / 'oscar-logs'}/"

    # 3. sync-to-computer with --sherlock resolves Sherlock project/scratch paths
    commands.clear()
    monkeypatch.setattr("cyber_steering.cluster._sherlock_user", lambda _host: "alice")
    res_sh = runner.invoke(app, ["sync-to-computer", "--sherlock"])
    assert res_sh.exit_code == 0, res_sh.output
    rsync_sh = [c for c in commands if c[0] == "rsync"]
    assert len(rsync_sh) == 2
    assert rsync_sh[0][-2] == "sherlock:/home/users/alice/arrow-ai-csci2470/"
    assert rsync_sh[1][-2] == "sherlock:/scratch/users/alice/arrow-ai-csci2470-data/logs/"
    assert rsync_sh[1][-1] == f"{tmp_path / 'outputs' / 'oscar-logs' / 'sherlock'}/"
