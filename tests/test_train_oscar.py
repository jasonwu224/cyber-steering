from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from cyber_steering.cli import app
from cyber_steering.oscar import (
    CMD_EXIT_SENTINEL_PREFIX,
    NODE_SENTINEL_PREFIX,
    OscarBaseConfig,
    build_interact_command,
    build_remote_command_script,
    build_rsync_command,
    parse_exit_code,
    run_on_oscar,
)
from cyber_steering.sft_config import load_sft_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_sft_config_loads_oscar_defaults_and_section() -> None:
    cfg = load_sft_config(REPO_ROOT / "configs" / "training" / "qwen35_4b_bc1.yaml")
    assert cfg.oscar.host == "oscar"
    assert cfg.oscar.partition == "gpu"
    assert cfg.oscar.memory == "48g"
    assert cfg.oscar.walltime == "04:00:00"
    assert cfg.oscar.remote_venv == "~/arrow-ai-csci2470/.venv-train"


def test_oscar_base_config_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        OscarBaseConfig.model_validate({"host": "oscar", "not_a_field": True})


def test_build_remote_command_script_and_parse_exit_code() -> None:
    cfg = OscarBaseConfig(
        remote_project_dir="~/arrow-ai-csci2470",
        remote_data_dir="~/scratch/arrow-ai-csci2470-data",
        remote_venv="~/arrow-ai-csci2470/.venv-train",
        module_loads=["cuda"],
    )
    script = build_remote_command_script("python -m cyber_steering.cli train cfg.yaml", cfg)
    assert NODE_SENTINEL_PREFIX in script
    assert "export HF_HOME=~/scratch/arrow-ai-csci2470-data/hf_cache" in script
    assert "source ~/arrow-ai-csci2470/.venv-train/bin/activate" in script
    assert f'python -m cyber_steering.cli train cfg.yaml; echo "{CMD_EXIT_SENTINEL_PREFIX}$?"' in (
        script
    )

    assert parse_exit_code(f'echo "{CMD_EXIT_SENTINEL_PREFIX}$?"') is None
    assert parse_exit_code(f"{CMD_EXIT_SENTINEL_PREFIX}0") == 0
    assert parse_exit_code(f"\x1b[31m{CMD_EXIT_SENTINEL_PREFIX}2\x1b[0m") == 2


def test_build_rsync_command_scoped_and_socket_aware(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "configs").mkdir()
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")

    cfg = OscarBaseConfig(host="oscar", remote_project_dir="~/arrow-ai-csci2470")
    cmd_no_sock = build_rsync_command(cfg, local_root=tmp_path)
    assert cmd_no_sock[:2] == ["rsync", "-azR"]
    assert "src" in cmd_no_sock
    assert "pyproject.toml" in cmd_no_sock
    assert "configs" in cmd_no_sock
    assert cmd_no_sock[-1] == "oscar:~/arrow-ai-csci2470/"
    assert "-e" not in cmd_no_sock

    sock = tmp_path / "ctrl.sock"
    cmd_with_sock = build_rsync_command(cfg, local_root=tmp_path, sock_path=sock)
    assert "-e" in cmd_with_sock
    e_idx = cmd_with_sock.index("-e")
    assert str(sock) in cmd_with_sock[e_idx + 1]


def test_run_on_oscar_streams_live_and_returns_exit_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    log_file = tmp_path / "train.log"
    synced: list[bool] = []
    closed: list[bool] = []

    monkeypatch.setattr(
        "cyber_steering.oscar.start_control_master", lambda _host, echo=True: None
    )
    monkeypatch.setattr(
        "cyber_steering.oscar.close_control_master",
        lambda _host, _sock: closed.append(True),
    )
    monkeypatch.setattr(
        "cyber_steering.oscar.sync_to_oscar",
        lambda *_args, **_kwargs: synced.append(True),
    )

    # Use a real OS pipe pair to simulate the PTY master/slave stream cleanly.
    r_fd, w_fd = os.pipe()
    in_r_fd, in_w_fd = os.pipe()
    os.write(
        w_fd,
        (
            f"{NODE_SENTINEL_PREFIX}gpu2605.oscar.ccv.brown.edu\n"
            "step 10/50 loss=1.23\n"
            f"{CMD_EXIT_SENTINEL_PREFIX}0\n"
        ).encode(),
    )
    os.close(w_fd)

    class FakePopen:
        def __init__(self, _cmd: list[str], **_kw: Any) -> None:
            self.returncode = 0

        def poll(self) -> int | None:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            pass

    monkeypatch.setattr("cyber_steering.oscar.pty.openpty", lambda: (r_fd, in_r_fd))
    monkeypatch.setattr("cyber_steering.oscar.os.write", lambda _fd, data: len(data))
    monkeypatch.setattr("cyber_steering.oscar.subprocess.Popen", FakePopen)

    cfg = OscarBaseConfig()
    rc = run_on_oscar(
        cfg,
        "python -m cyber_steering.cli train cfg.yaml",
        log_path=log_file,
        echo=False,
        sync=True,
        local_root=tmp_path,
    )
    os.close(in_w_fd)

    assert rc == 0
    assert synced == [True]
    assert closed == [True]
    assert "step 10/50 loss=1.23" in log_file.read_text(encoding="utf-8")


def test_cli_train_local_calls_run_sft(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, Any] = {}

    def fake_run_sft(cfg: Any, **kwargs: Any) -> Path:
        captured["name"] = cfg.name
        captured.update(kwargs)
        return tmp_path

    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr("cyber_steering.cli.run_sft", fake_run_sft)

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "train",
            "configs/training/qwen35_4b_bc1.yaml",
            "--limit",
            "50",
            "--max-steps",
            "10",
            "--output-dir",
            str(tmp_path / "out"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert captured["name"] == "qwen35_4b_bc1"
    assert captured["limit"] == 50
    assert captured["max_steps"] == 10
    assert captured["output_dir"] == tmp_path / "out"


@pytest.mark.parametrize(
    "argv",
    [
        [
            "train",
            "configs/training/qwen35_4b_bc1.yaml",
            "--oscar",
            "--oscar-host",
            "oscar-alt",
            "--oscar-time",
            "03:00:00",
            "--oscar-feature",
            "a5000",
            "--oscar-memory",
            "64g",
            "--no-sync",
            "--limit",
            "200",
            "--max-steps",
            "25",
        ],
        [
            "--oscar",
            "--oscar-host",
            "oscar-alt",
            "--oscar-time",
            "03:00:00",
            "--oscar-feature",
            "a5000",
            "--oscar-memory",
            "64g",
            "--no-sync",
            "train",
            "configs/training/qwen35_4b_bc1.yaml",
            "--limit",
            "200",
            "--max-steps",
            "25",
        ],
    ],
)
def test_cli_train_oscar_composable_before_and_after_subcommand(
    monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    captured: dict[str, Any] = {}

    def fake_run_on_oscar(oscar_cfg: OscarBaseConfig, remote_cmd: str, **kwargs: Any) -> int:
        captured["oscar_cfg"] = oscar_cfg
        captured["remote_cmd"] = remote_cmd
        captured.update(kwargs)
        return 0

    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr("cyber_steering.cli.run_on_oscar", fake_run_on_oscar)

    runner = CliRunner()
    res = runner.invoke(app, argv)
    assert res.exit_code == 0, res.output

    oscar_cfg: OscarBaseConfig = captured["oscar_cfg"]
    assert oscar_cfg.host == "oscar-alt"
    assert oscar_cfg.walltime == "03:00:00"
    assert oscar_cfg.feature == "a5000"
    assert oscar_cfg.memory == "64g"
    assert build_interact_command(oscar_cfg) == (
        "interact -q gpu -g 1 -n 4 -m 64g -t 03:00:00 -f a5000"
    )
    assert captured["sync"] is False

    remote_cmd: str = captured["remote_cmd"]
    assert "--oscar" not in remote_cmd
    assert "python -m cyber_steering.cli train configs/training/qwen35_4b_bc1.yaml" in remote_cmd
    assert "--limit 200" in remote_cmd
    assert "--max-steps 25" in remote_cmd
    assert "--output-dir '~/scratch/arrow-ai-csci2470-data/models/qwen35_4b_bc1'" in remote_cmd


def test_cli_root_oscar_flag_works_with_eval_too(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    entered: dict[str, Any] = {}

    class FakeOscarSession:
        def __init__(self, oscar_cfg: Any, *, model_id: str, **_kwargs: Any) -> None:
            entered["host"] = oscar_cfg.host
            entered["model_id"] = model_id
            self.base_url = "http://127.0.0.1:8000/v1"

        def __enter__(self) -> FakeOscarSession:
            entered["entered"] = True
            return self

        def __exit__(self, *_args: Any) -> None:
            pass

        def recent_logs(self, n: int = 6) -> list[str]:
            return []

    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr("cyber_steering.cli.OscarVLLMSession", FakeOscarSession)
    monkeypatch.setattr(
        "cyber_steering.cli.run_eval_suite", lambda *_args, **_kw: ({}, tmp_path)
    )

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "--oscar",
            "--oscar-host",
            "oscar-root",
            "eval",
            "configs/evals/qwen3_4b_baseline.yaml",
            "--limit",
            "1",
        ],
    )
    assert res.exit_code == 0, res.output
    assert entered["entered"] is True
    assert entered["host"] == "oscar-root"
