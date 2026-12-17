from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from cyber_steering.cli import app
from cyber_steering.evaluations.ui import (
    EvalTerminalUI,
    apply_new_eval_records,
    parse_eval_total_tasks,
)
from cyber_steering.oscar import (
    CMD_EXIT_SENTINEL_PREFIX,
    NODE_SENTINEL_PREFIX,
    OSCAR_LOGS_LOCAL_DIR,
    OscarBaseConfig,
    build_interact_command,
    build_remote_command_script,
    build_rsync_command,
    build_sbatch_script,
    dedupe_oscar_jobs,
    follow_oscar_job,
    get_oscar_job_state,
    oscar_queue_states,
    parse_exit_code,
    pull_oscar_logs_dir,
    remote_logs_dir,
    resolve_oscar_job,
    run_on_oscar,
    submit_sbatch_on_oscar,
)
from cyber_steering.sft_config import load_sft_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_sft_config_loads_oscar_defaults_and_section() -> None:
    cfg = load_sft_config(REPO_ROOT / "configs" / "training" / "qwen35_4b_bc1.yaml")
    assert cfg.oscar.host == "oscar"
    assert cfg.oscar.mode == "sbatch"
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


def test_build_sbatch_script_with_and_without_feature() -> None:
    cfg = OscarBaseConfig(
        mode="sbatch",
        partition="gpu",
        gpus=1,
        cpus=4,
        memory="48g",
        walltime="04:00:00",
        feature="a5000|geforce3090",
        remote_project_dir="~/arrow-ai-csci2470",
        remote_data_dir="~/scratch/arrow-ai-csci2470-data",
        remote_venv="~/arrow-ai-csci2470/.venv-train",
        module_loads=["cuda"],
    )
    script = build_sbatch_script(
        "python -m cyber_steering.cli train configs/training/qwen35_4b_bc1.yaml",
        cfg,
        job_name="qwen35_4b_bc1",
    )
    assert "#SBATCH --job-name=qwen35_4b_bc1" in script
    assert "#SBATCH --partition=gpu" in script
    assert "#SBATCH --gres=gpu:1" in script
    assert "#SBATCH --mem=48g" in script
    assert "#SBATCH --time=04:00:00" in script
    assert "#SBATCH --constraint=a5000|geforce3090" in script
    assert "export PYTHONUNBUFFERED=1" in script
    assert "export HF_HOME=~/scratch/arrow-ai-csci2470-data/hf_cache" in script
    assert "source ~/arrow-ai-csci2470/.venv-train/bin/activate" in script

    cfg_plain = OscarBaseConfig(mode="sbatch")
    plain_script = build_sbatch_script("echo hi", cfg_plain, job_name="plain")
    assert "--constraint=" not in plain_script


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


def test_submit_sbatch_on_oscar_parses_job_id_and_records_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    jobs_file = tmp_path / "oscar_jobs.json"
    submitted: dict[str, Any] = {}

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        submitted["cmd"] = cmd
        submitted["input"] = kwargs.get("input", "")
        return subprocess.CompletedProcess(cmd, 0, "1234567;oscar\n", "")

    monkeypatch.setattr("cyber_steering.oscar.subprocess.run", fake_run)
    cfg = OscarBaseConfig(mode="sbatch")
    entry = submit_sbatch_on_oscar(
        cfg,
        "python -m cyber_steering.cli train cfg.yaml",
        job_name="qwen35_4b_bc1",
        sync=False,
        echo=False,
        jobs_path=jobs_file,
    )

    assert entry["job_id"] == "1234567"
    assert entry["log_path"] == "~/scratch/arrow-ai-csci2470-data/logs/qwen35_4b_bc1-1234567.log"
    remote = submitted["cmd"][-1]
    assert "sbatch --parsable" in remote
    assert (
        '--output="$HOME/scratch/arrow-ai-csci2470-data/logs/qwen35_4b_bc1-%j.log"'
        in remote
    )
    assert (
        '--error="$HOME/scratch/arrow-ai-csci2470-data/logs/qwen35_4b_bc1-%j.log"'
        in remote
    )
    assert "--output=~/" not in remote
    assert "#SBATCH --job-name=qwen35_4b_bc1" in submitted["input"]

    cached_latest = resolve_oscar_job(jobs_path=jobs_file)
    assert cached_latest is not None
    assert cached_latest["job_id"] == "1234567"
    assert resolve_oscar_job("1234567", jobs_path=jobs_file) == cached_latest

    recorded = submit_sbatch_on_oscar(
        cfg,
        "python -m cyber_steering.cli eval cfg.yaml",
        job_name="qwen3_4b_baseline",
        sync=False,
        echo=False,
        jobs_path=jobs_file,
        job_meta={
            "results_remote": "~/scratch/arrow-ai-csci2470-data/evals/run_a",
            "results_local": "/tmp/outputs/run_a",
            "job_id": "should-not-overwrite",
        },
    )
    assert recorded["job_id"] == "1234567"
    assert recorded["results_remote"].endswith("run_a")
    assert recorded["results_local"] == "/tmp/outputs/run_a"
    assert resolve_oscar_job(jobs_path=jobs_file)["results_local"] == "/tmp/outputs/run_a"


def test_get_oscar_job_state_squeue_and_sacct_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_squeue_running(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, "RUNNING|gpu2605\n", "")

    monkeypatch.setattr("cyber_steering.oscar.subprocess.run", fake_squeue_running)
    assert get_oscar_job_state("oscar", "999") == ("RUNNING", "gpu2605")

    def fake_sacct_failed(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        if "squeue" in cmd[-1]:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 0, "OUT_OF_MEMORY|0:125\n", "")

    monkeypatch.setattr("cyber_steering.oscar.subprocess.run", fake_sacct_failed)
    assert get_oscar_job_state("oscar", "999") == ("OUT_OF_MEMORY", "0:125")


def test_follow_oscar_job_completes_fails_and_detaches_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    states = iter([("PENDING", "Resources"), ("RUNNING", "gpu2605"), ("COMPLETED", "0:0")])
    terminated: list[bool] = []

    class FakeTailPopen:
        def __init__(self, _cmd: list[str], **_kw: Any) -> None:
            self._alive = True

        def poll(self) -> int | None:
            return None if self._alive else 0

        def terminate(self) -> None:
            self._alive = False
            terminated.append(True)

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def kill(self) -> None:
            self._alive = False

    monkeypatch.setattr(
        "cyber_steering.oscar.get_oscar_job_state",
        lambda _host, _jid, sock_path=None: next(states),
    )
    monkeypatch.setattr("cyber_steering.oscar.subprocess.Popen", FakeTailPopen)
    monkeypatch.setattr("cyber_steering.oscar.time.sleep", lambda _s: None)

    rc = follow_oscar_job("oscar", "123", "~/logs/123.log", poll_interval_s=0.01, echo=False)
    assert rc == 0
    assert terminated == [True]

    # Ctrl-C during follow detaches cleanly with exit 0 and does NOT cancel the job
    terminated.clear()
    cancel_called: list[bool] = []

    def raise_interrupt(_s: float) -> None:
        raise KeyboardInterrupt

    states_interrupt = iter([("RUNNING", "gpu2605"), ("RUNNING", "gpu2605")])
    monkeypatch.setattr(
        "cyber_steering.oscar.get_oscar_job_state",
        lambda _host, _jid, sock_path=None: next(states_interrupt),
    )
    monkeypatch.setattr("cyber_steering.oscar.time.sleep", raise_interrupt)
    monkeypatch.setattr(
        "cyber_steering.oscar.cancel_oscar_job",
        lambda *_a, **_kw: cancel_called.append(True),
    )

    rc_detach = follow_oscar_job("oscar", "123", "~/logs/123.log", poll_interval_s=0.01, echo=False)
    assert rc_detach == 0
    assert terminated == [True]
    assert cancel_called == []


def test_run_on_oscar_interact_streams_live_and_returns_exit_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    log_file = tmp_path / "train.log"
    synced: list[bool] = []
    closed: list[bool] = []

    monkeypatch.setattr(
        "cyber_steering.oscar.start_control_master", lambda _host, echo=True, **_kw: None
    )
    monkeypatch.setattr(
        "cyber_steering.oscar.close_control_master",
        lambda _host, _sock, **_kw: closed.append(True),
    )
    monkeypatch.setattr(
        "cyber_steering.oscar.sync_to_oscar",
        lambda *_args, **_kwargs: synced.append(True),
    )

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

    cfg = OscarBaseConfig(mode="interact")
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
            "--oscar-mode",
            "interact",
            "--oscar-host",
            "oscar-alt",
            "--oscar-time",
            "03:00:00",
            "--oscar-feature",
            "a5000",
            "--oscar-memory",
            "64g",
            "--no-sync",
            "--no-follow",
            "--limit",
            "200",
            "--max-steps",
            "25",
        ],
        [
            "--oscar",
            "--oscar-mode",
            "interact",
            "--oscar-host",
            "oscar-alt",
            "--oscar-time",
            "03:00:00",
            "--oscar-feature",
            "a5000",
            "--oscar-memory",
            "64g",
            "--no-sync",
            "--no-follow",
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
    assert "cyber-steering train" in res.output
    assert "Max steps" in res.output
    assert "25" in res.output

    oscar_cfg: OscarBaseConfig = captured["oscar_cfg"]
    assert oscar_cfg.mode == "interact"
    assert oscar_cfg.host == "oscar-alt"
    assert oscar_cfg.walltime == "03:00:00"
    assert oscar_cfg.feature == "a5000"
    assert oscar_cfg.memory == "64g"
    assert build_interact_command(oscar_cfg) == (
        "interact -q gpu -g 1 -n 4 -m 64g -t 03:00:00 -f a5000"
    )
    assert captured["sync"] is False
    assert captured["follow"] is False
    assert captured["job_name"] == "qwen35_4b_bc1"

    remote_cmd: str = captured["remote_cmd"]
    assert "--oscar" not in remote_cmd
    assert "python -m cyber_steering.cli train configs/training/qwen35_4b_bc1.yaml" in remote_cmd
    assert "--limit 200" in remote_cmd
    assert "--max-steps 25" in remote_cmd
    assert "--output-dir '~/scratch/arrow-ai-csci2470-data/models/qwen35_4b_bc1'" in remote_cmd


def test_cli_train_oscar_defaults_to_sbatch_and_follow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_run_on_oscar(oscar_cfg: OscarBaseConfig, remote_cmd: str, **kwargs: Any) -> int:
        captured["oscar_cfg"] = oscar_cfg
        captured.update(kwargs)
        return 0

    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr("cyber_steering.cli.run_on_oscar", fake_run_on_oscar)

    runner = CliRunner()
    res = runner.invoke(app, ["train", "configs/training/qwen35_4b_bc1.yaml", "--oscar"])
    assert res.exit_code == 0, res.output
    assert captured["oscar_cfg"].mode == "sbatch"
    assert captured["follow"] is True
    assert captured["sync"] is True


def test_cli_oscar_logs_status_and_cancel_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    followed: dict[str, Any] = {}
    cancelled: list[tuple[str, str]] = []

    monkeypatch.setattr(
        "cyber_steering.cli.load_oscar_jobs",
        lambda jobs_path=None: [
            {
                "job_id": "555111",
                "host": "oscar",
                "log_path": "~/scratch/arrow-ai-csci2470-data/logs/qwen35_4b_bc1-555111.log",
            }
        ],
    )
    monkeypatch.setattr(
        "cyber_steering.cli.start_control_master", lambda _host, echo=True, **_kw: None
    )
    monkeypatch.setattr(
        "cyber_steering.cli.close_control_master", lambda _host, _sock, **_kw: None
    )
    monkeypatch.setattr(
        "cyber_steering.cli.follow_oscar_job",
        lambda host, jid, log_path, **_kw: followed.update(
            {"host": host, "job_id": jid, "log_path": log_path}
        )
        or 0,
    )
    monkeypatch.setattr(
        "cyber_steering.cli.oscar_job_status",
        lambda _host, echo=True, **_kw: "JOBID NAME STATE\n555111 qwen35_4b_bc1 RUNNING\n",
    )
    monkeypatch.setattr(
        "cyber_steering.cli.cancel_oscar_job",
        lambda host, jid, echo=True, **_kw: cancelled.append((host, jid)),
    )

    runner = CliRunner()
    logs_res = runner.invoke(app, ["oscar-logs"])
    assert logs_res.exit_code == 0, logs_res.output
    assert followed["job_id"] == "555111"
    assert followed["log_path"].endswith("555111.log")

    status_res = runner.invoke(app, ["oscar-status"])
    assert status_res.exit_code == 0, status_res.output
    assert "555111" in status_res.output

    cancel_res = runner.invoke(app, ["oscar-cancel", "555111"])
    assert cancel_res.exit_code == 0, cancel_res.output
    assert cancelled == [("oscar", "555111")]


def test_oscar_logs_pulls_linked_results_around_the_log_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pulls: list[dict[str, Any]] = []
    followed: dict[str, Any] = {}

    monkeypatch.setattr(
        "cyber_steering.cli.load_oscar_jobs",
        lambda jobs_path=None: [
            {
                "job_id": "555111",
                "host": "oscar",
                "log_path": "~/scratch/logs/eval-555111.log",
                "results_remote": "~/scratch/arrow-ai-csci2470-data/evals/run_a",
                "results_local": "/tmp/outputs/run_a",
            }
        ],
    )
    monkeypatch.setattr(
        "cyber_steering.cli.start_control_master", lambda _host, echo=True, **_kw: None
    )
    monkeypatch.setattr(
        "cyber_steering.cli.close_control_master", lambda _host, _sock, **_kw: None
    )

    def fake_follow(_host: str, _jid: str, _log_path: str, **kwargs: Any) -> int:
        followed["on_tick"] = kwargs.get("on_tick")
        return 0

    monkeypatch.setattr("cyber_steering.cli.follow_oscar_job", fake_follow)

    def fake_pull(cfg: OscarBaseConfig, **kwargs: Any) -> None:
        pulls.append({"host": cfg.host, "echo": kwargs["echo"], **kwargs})

    monkeypatch.setattr("cyber_steering.cli.pull_from_oscar", fake_pull)

    res = CliRunner().invoke(app, ["oscar-logs"])
    assert res.exit_code == 0, res.output
    assert [item["echo"] for item in pulls] == [True, True]
    assert pulls[0]["remote_dir"].endswith("run_a")
    assert str(pulls[0]["local_dir"]).endswith("run_a")
    followed["on_tick"]()
    assert pulls[-1]["echo"] is False


def test_oscar_logs_skips_pull_when_job_has_no_result_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pulls: list[int] = []
    followed: dict[str, Any] = {}
    monkeypatch.setattr(
        "cyber_steering.cli.load_oscar_jobs",
        lambda jobs_path=None: [
            {"job_id": "1", "host": "oscar", "log_path": "/tmp/j.log"}
        ],
    )
    monkeypatch.setattr(
        "cyber_steering.cli.start_control_master", lambda _host, echo=True, **_kw: None
    )
    monkeypatch.setattr(
        "cyber_steering.cli.close_control_master", lambda _host, _sock, **_kw: None
    )

    def fake_follow(*_args: Any, **kwargs: Any) -> int:
        followed.update(kwargs)
        return 0

    monkeypatch.setattr("cyber_steering.cli.follow_oscar_job", fake_follow)
    monkeypatch.setattr(
        "cyber_steering.cli.pull_from_oscar", lambda *_args, **_kwargs: pulls.append(1)
    )

    res = CliRunner().invoke(app, ["oscar-logs"])
    assert res.exit_code == 0, res.output
    assert pulls == []
    assert "Tailing the log only" in res.output
    assert followed.get("on_log_line") is None
    assert followed["echo"] is True


def test_oscar_logs_pull_failure_keeps_success_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "cyber_steering.cli.load_oscar_jobs",
        lambda jobs_path=None: [
            {
                "job_id": "9",
                "host": "oscar",
                "log_path": "/tmp/j.log",
                "results_remote": "~/scratch/evals/run",
                "results_local": "/tmp/run",
            }
        ],
    )
    monkeypatch.setattr(
        "cyber_steering.cli.start_control_master", lambda _host, echo=True, **_kw: None
    )
    monkeypatch.setattr(
        "cyber_steering.cli.close_control_master", lambda _host, _sock, **_kw: None
    )
    monkeypatch.setattr(
        "cyber_steering.cli.follow_oscar_job", lambda *_args, **_kwargs: 0
    )

    def boom(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("rsync failed")

    monkeypatch.setattr("cyber_steering.cli.pull_from_oscar", boom)
    res = CliRunner().invoke(app, ["oscar-logs"])
    assert res.exit_code == 0, res.output
    assert "Result sync failed" in res.output


def test_follow_tick_error_does_not_fail_a_finished_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "cyber_steering.oscar.get_oscar_job_state",
        lambda *_args, **_kwargs: ("COMPLETED", ""),
    )
    calls = {"n": 0}

    def bad() -> None:
        calls["n"] += 1
        raise RuntimeError("sync")

    rc = follow_oscar_job(
        "oscar",
        "1",
        "/tmp/log",
        echo=False,
        on_tick=bad,
        tick_interval_s=0,
    )
    assert rc == 0
    assert calls["n"] == 1


def test_parse_and_replay_eval_progress_without_double_count() -> None:
    line = "[eval] starting model=qwen total_tasks=1211 dry_run=False"
    assert parse_eval_total_tasks(line) == 1211
    assert parse_eval_total_tasks("[eval] 3/1211 (1.0s) last=t") is None

    ui = EvalTerminalUI(model_name="m", total_tasks=1)
    ui.set_total(1211)
    assert ui.total_tasks == 1211
    records = {
        "a": {"task_id": "a", "suite": "ab_gen", "refused": True, "latency_s": 1.5},
    }
    seen: set[str] = set()
    assert apply_new_eval_records(ui, records, seen) == 1
    assert apply_new_eval_records(ui, records, seen) == 0
    assert ui._completed == 1
    assert ui._ab_refused == 1


def test_follow_sends_finished_log_to_callback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "cyber_steering.oscar.get_oscar_job_state",
        lambda *_args, **_kwargs: ("COMPLETED", ""),
    )

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert kwargs.get("capture_output") is True
        text = "[eval] starting model=m total_tasks=4\n"
        return subprocess.CompletedProcess(cmd, 0, text, "")

    monkeypatch.setattr("cyber_steering.oscar.subprocess.run", fake_run)
    lines: list[str] = []
    rc = follow_oscar_job(
        "oscar",
        "1",
        "/tmp/log",
        echo=False,
        on_log_line=lines.append,
    )
    assert rc == 0
    assert lines == ["[eval] starting model=m total_tasks=4"]


def test_oscar_logs_uses_eval_panel_when_stdout_is_a_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    followed: dict[str, Any] = {}
    created: list[Any] = []

    class FakePanel:
        def __init__(self, **_kwargs: Any) -> None:
            self.totals: list[int] = []
            created.append(self)

        def __enter__(self) -> FakePanel:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def set_total(self, total: int) -> None:
            self.totals.append(total)

        def set_current(self, _suite: str, _task_id: str) -> None:
            return None

        def record_completed(self, _record: dict[str, Any]) -> None:
            return None

        def print_summary(self, _summary: dict[str, Any], _output_dir: str) -> None:
            return None

    monkeypatch.setattr(
        "cyber_steering.cli.load_oscar_jobs",
        lambda jobs_path=None: [
            {
                "job_id": "42",
                "host": "oscar",
                "job_name": "qwen_eval",
                "log_path": "/tmp/eval.log",
                "results_remote": "~/scratch/evals/run",
                "results_local": "/tmp/run",
            }
        ],
    )
    monkeypatch.setattr(
        "cyber_steering.cli.start_control_master", lambda _host, echo=True, **_kw: None
    )
    monkeypatch.setattr(
        "cyber_steering.cli.close_control_master", lambda _host, _sock, **_kw: None
    )
    monkeypatch.setattr("cyber_steering.cli.pull_from_oscar", lambda *_a, **_k: None)
    monkeypatch.setattr("cyber_steering.cli._stdout_is_tty", lambda: True)
    monkeypatch.setattr("cyber_steering.cli.EvalTerminalUI", FakePanel)

    def fake_follow(*_args: Any, **kwargs: Any) -> int:
        followed["echo"] = kwargs.get("echo")
        followed["on_log_line"] = kwargs.get("on_log_line")
        kwargs["on_log_line"]("[eval] starting model=m total_tasks=12")
        return 0

    monkeypatch.setattr("cyber_steering.cli.follow_oscar_job", fake_follow)
    res = CliRunner().invoke(app, ["oscar-logs"])
    assert res.exit_code == 0, res.output
    assert followed["echo"] is False
    assert followed["on_log_line"] is not None
    assert created[0].totals == [12]
    assert "Eval progress panel" in res.output


def _cached_eval_job(
    job_id: str,
    *,
    name: str,
    remote: str,
    host: str = "oscar",
    log_path: str | None = None,
) -> dict[str, Any]:
    return {
        "job_id": job_id,
        "host": host,
        "job_name": name,
        "log_path": log_path or f"~/scratch/arrow-ai-csci2470-data/logs/{name}-{job_id}.log",
        "results_remote": remote,
        "results_local": f"/tmp/outputs/{name}",
    }


def _patch_oscar_logs_io(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    followed: dict[str, Any] = {}
    monkeypatch.setattr(
        "cyber_steering.cli.start_control_master", lambda _host, echo=True, **_kw: None
    )
    monkeypatch.setattr("cyber_steering.cli.close_control_master", lambda _host, _sock, **_kw: None)

    def fake_follow(_host: str, job_id: str, log_path: str, **kwargs: Any) -> int:
        followed["host"] = _host
        followed["job_id"] = job_id
        followed["log_path"] = log_path
        followed["on_tick"] = kwargs.get("on_tick")
        followed["echo"] = kwargs.get("echo")
        return 0

    monkeypatch.setattr("cyber_steering.cli.follow_oscar_job", fake_follow)
    return followed


def test_dedupe_oscar_jobs_keeps_latest_record_and_last_write_order() -> None:
    jobs = [
        {"job_id": "1", "job_name": "first"},
        {"job_id": "2", "job_name": "middle"},
        {"job_id": "1", "job_name": "first-again"},
        {"job_id": "", "job_name": "skip"},
    ]
    deduped = dedupe_oscar_jobs(jobs)
    assert [entry["job_id"] for entry in deduped] == ["2", "1"]
    assert deduped[-1]["job_name"] == "first-again"


def test_remote_logs_dir_keeps_tilde_parent() -> None:
    assert (
        remote_logs_dir("~/scratch/arrow-ai-csci2470-data/logs/eval-9.log")
        == "~/scratch/arrow-ai-csci2470-data/logs"
    )
    assert remote_logs_dir("eval-9.log") is None
    assert remote_logs_dir("  ") is None


def test_oscar_queue_states_reads_one_squeue(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert "squeue --me -h -o '%i %T'" in cmd[-1]
        return subprocess.CompletedProcess(cmd, 0, "111 RUNNING\n222 PENDING\n", "")

    monkeypatch.setattr("cyber_steering.oscar.subprocess.run", fake_run)
    assert oscar_queue_states("oscar") == {"111": "RUNNING", "222": "PENDING"}

    def failed(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, "", "nope")

    monkeypatch.setattr("cyber_steering.oscar.subprocess.run", failed)
    assert oscar_queue_states("oscar") == {}


def test_pull_oscar_logs_dir_rsyncs_and_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cmds: list[list[str]] = []

    def ok(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr("cyber_steering.oscar.subprocess.run", ok)
    dest = tmp_path / "oscar-logs"
    pull_oscar_logs_dir(
        OscarBaseConfig(host="oscar"),
        remote_dir="~/scratch/arrow-ai-csci2470-data/logs",
        local_dir=dest,
        echo=False,
    )
    assert cmds[0][-2] == "oscar:~/scratch/arrow-ai-csci2470-data/logs/"
    assert cmds[0][-1] == f"{dest}/"

    def failed(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, "", "")

    monkeypatch.setattr("cyber_steering.oscar.subprocess.run", failed)
    with pytest.raises(RuntimeError, match="Logs not pulled"):
        pull_oscar_logs_dir(
            OscarBaseConfig(host="oscar"),
            remote_dir="~/scratch/arrow-ai-csci2470-data/logs",
            local_dir=dest,
            echo=False,
        )


def test_oscar_logs_prompts_and_syncs_every_cached_job(monkeypatch: pytest.MonkeyPatch) -> None:
    jobs = [
        _cached_eval_job("111", name="oldest", remote="~/scratch/evals/oldest"),
        _cached_eval_job("222", name="middle", remote="~/scratch/evals/middle"),
        _cached_eval_job("333", name="newest", remote="~/scratch/evals/newest"),
    ]
    pulls: list[str] = []
    followed = _patch_oscar_logs_io(monkeypatch)
    monkeypatch.setattr("cyber_steering.cli.load_oscar_jobs", lambda jobs_path=None: jobs)
    monkeypatch.setattr("cyber_steering.cli._stdout_is_tty", lambda: True)
    monkeypatch.setattr(
        "cyber_steering.cli.oscar_queue_states",
        lambda _host, sock_path=None: {"333": "RUNNING"},
    )

    def fake_pull(_cfg: OscarBaseConfig, **kwargs: Any) -> None:
        pulls.append(kwargs["remote_dir"])

    monkeypatch.setattr("cyber_steering.cli.pull_from_oscar", fake_pull)

    class FakePanel:
        def __enter__(self) -> FakePanel:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def print_summary(self, *_args: Any) -> None:
            return None

    monkeypatch.setattr("cyber_steering.cli.EvalTerminalUI", lambda **_kwargs: FakePanel())
    res = CliRunner().invoke(app, ["oscar-logs"], input="2\n")
    assert res.exit_code == 0, res.output
    assert "Choose a job log to follow" in res.output
    assert "333" in res.output and "RUNNING" in res.output
    assert "not queued" in res.output
    assert "unknown time" in res.output
    assert "Submitted" in res.output
    assert res.output.index("333") < res.output.index("none")
    assert followed["job_id"] == "222"
    assert pulls[:3] == [
        "~/scratch/evals/oldest",
        "~/scratch/evals/middle",
        "~/scratch/evals/newest",
    ]


def test_oscar_logs_menu_orders_by_eastern_submit_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import UTC, datetime

    later = datetime(2026, 12, 5, 17, 0, tzinfo=UTC).timestamp()
    earlier = datetime(2026, 12, 5, 15, 0, tzinfo=UTC).timestamp()
    jobs = [
        _cached_eval_job("222", name="earlier", remote="~/scratch/evals/earlier"),
        _cached_eval_job("111", name="later", remote="~/scratch/evals/later"),
    ]
    jobs[0]["submitted_at"] = earlier
    jobs[1]["submitted_at"] = later
    followed = _patch_oscar_logs_io(monkeypatch)
    monkeypatch.setattr("cyber_steering.cli.load_oscar_jobs", lambda jobs_path=None: jobs)
    monkeypatch.setattr("cyber_steering.cli._stdout_is_tty", lambda: True)
    monkeypatch.setattr(
        "cyber_steering.cli.oscar_queue_states",
        lambda _host, sock_path=None: {},
    )
    monkeypatch.setattr("cyber_steering.cli.pull_from_oscar", lambda *_a, **_k: None)
    monkeypatch.setattr(
        "cyber_steering.cli.EvalTerminalUI",
        lambda **_kwargs: type(
            "Panel",
            (),
            {
                "__enter__": lambda self: self,
                "__exit__": lambda self, *_a: None,
                "print_summary": lambda self, *_a: None,
            },
        )(),
    )
    res = CliRunner().invoke(app, ["oscar-logs"], input="1\n")
    assert res.exit_code == 0, res.output
    assert res.output.index("111") < res.output.index("222")
    assert "2026-12-05 12:00 EST" in res.output
    assert "2026-12-05 10:00 EST" in res.output
    assert followed["job_id"] == "111"


def test_oscar_logs_none_skips_the_live_log(monkeypatch: pytest.MonkeyPatch) -> None:
    jobs = [
        _cached_eval_job("111", name="older", remote="~/scratch/evals/older"),
        _cached_eval_job("222", name="newer", remote="~/scratch/evals/newer"),
    ]
    pulls: list[str] = []
    followed = _patch_oscar_logs_io(monkeypatch)
    monkeypatch.setattr("cyber_steering.cli.load_oscar_jobs", lambda jobs_path=None: jobs)
    monkeypatch.setattr("cyber_steering.cli._stdout_is_tty", lambda: True)
    monkeypatch.setattr(
        "cyber_steering.cli.oscar_queue_states",
        lambda _host, sock_path=None: {},
    )

    def fake_pull(_cfg: OscarBaseConfig, **kwargs: Any) -> None:
        pulls.append(kwargs["remote_dir"])

    monkeypatch.setattr("cyber_steering.cli.pull_from_oscar", fake_pull)
    res = CliRunner().invoke(app, ["oscar-logs"], input="none\n")
    assert res.exit_code == 0, res.output
    assert "Not following a log" in res.output
    assert "job_id" not in followed
    assert set(pulls) == {"~/scratch/evals/older", "~/scratch/evals/newer"}


def test_oscar_logs_non_tty_follows_newest_after_syncing_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs = [
        _cached_eval_job("111", name="older", remote="~/scratch/evals/older"),
        _cached_eval_job("222", name="newer", remote="~/scratch/evals/newer"),
    ]
    pulls: list[str] = []
    followed = _patch_oscar_logs_io(monkeypatch)
    monkeypatch.setattr("cyber_steering.cli.load_oscar_jobs", lambda jobs_path=None: jobs)
    monkeypatch.setattr("cyber_steering.cli._stdout_is_tty", lambda: False)

    def fake_pull(_cfg: OscarBaseConfig, **kwargs: Any) -> None:
        pulls.append(kwargs["remote_dir"])

    monkeypatch.setattr("cyber_steering.cli.pull_from_oscar", fake_pull)
    res = CliRunner().invoke(app, ["oscar-logs"])
    assert res.exit_code == 0, res.output
    assert "Choose a job log to follow" not in res.output
    assert followed["job_id"] == "222"
    assert "~/scratch/evals/older" in pulls
    assert "~/scratch/evals/newer" in pulls


def test_oscar_logs_explicit_id_does_not_sync_other_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    jobs = [
        _cached_eval_job("111", name="other", remote="~/scratch/evals/other"),
        _cached_eval_job("222", name="picked", remote="~/scratch/evals/picked"),
    ]
    pulls: list[str] = []
    followed = _patch_oscar_logs_io(monkeypatch)
    loaded = {"n": 0}

    def fake_load(jobs_path: Any = None) -> list[dict[str, Any]]:
        loaded["n"] += 1
        return jobs

    monkeypatch.setattr("cyber_steering.cli.load_oscar_jobs", fake_load)
    monkeypatch.setattr(
        "cyber_steering.cli.resolve_oscar_job",
        lambda job_id=None: jobs[1] if str(job_id) == "222" else None,
    )

    def fake_pull(_cfg: OscarBaseConfig, **kwargs: Any) -> None:
        pulls.append(kwargs["remote_dir"])

    monkeypatch.setattr("cyber_steering.cli.pull_from_oscar", fake_pull)
    res = CliRunner().invoke(app, ["oscar-logs", "222"])
    assert res.exit_code == 0, res.output
    assert loaded["n"] == 0
    assert followed["job_id"] == "222"
    assert pulls == ["~/scratch/evals/picked", "~/scratch/evals/picked"]
    assert "~/scratch/evals/other" not in pulls


def test_oscar_logs_failed_pull_does_not_skip_other_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    jobs = [
        _cached_eval_job("111", name="ok", remote="~/scratch/evals/ok"),
        _cached_eval_job("222", name="bad", remote="~/scratch/evals/bad"),
        _cached_eval_job("333", name="later", remote="~/scratch/evals/later"),
    ]
    pulls: list[str] = []
    followed = _patch_oscar_logs_io(monkeypatch)
    monkeypatch.setattr("cyber_steering.cli.load_oscar_jobs", lambda jobs_path=None: jobs)
    monkeypatch.setattr("cyber_steering.cli._stdout_is_tty", lambda: False)

    def fake_pull(_cfg: OscarBaseConfig, **kwargs: Any) -> None:
        if kwargs["remote_dir"].endswith("bad"):
            raise RuntimeError("rsync failed")
        pulls.append(kwargs["remote_dir"])

    monkeypatch.setattr("cyber_steering.cli.pull_from_oscar", fake_pull)
    res = CliRunner().invoke(app, ["oscar-logs"])
    assert res.exit_code == 0, res.output
    assert "Result sync failed" in res.output
    assert "~/scratch/evals/ok" in pulls
    assert "~/scratch/evals/later" in pulls
    assert followed["job_id"] == "333"


def test_oscar_logs_verbose_pulls_hpc_logs_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    jobs = [
        _cached_eval_job("111", name="one", remote="~/scratch/evals/one"),
        _cached_eval_job("222", name="two", remote="~/scratch/evals/two"),
    ]
    log_pulls: list[dict[str, Any]] = []
    followed = _patch_oscar_logs_io(monkeypatch)
    monkeypatch.setattr("cyber_steering.cli.load_oscar_jobs", lambda jobs_path=None: jobs)
    monkeypatch.setattr("cyber_steering.cli._stdout_is_tty", lambda: False)
    monkeypatch.setattr("cyber_steering.cli.pull_from_oscar", lambda *_a, **_k: None)

    def fake_logs(_cfg: OscarBaseConfig, **kwargs: Any) -> None:
        log_pulls.append(kwargs)

    monkeypatch.setattr("cyber_steering.cli.pull_oscar_logs_dir", fake_logs)

    quiet = CliRunner().invoke(app, ["oscar-logs"])
    assert quiet.exit_code == 0, quiet.output
    assert log_pulls == []

    log_pulls.clear()
    followed.clear()
    res = CliRunner().invoke(app, ["oscar-logs", "--verbose"])
    assert res.exit_code == 0, res.output
    assert followed["job_id"] == "222"
    assert [item["echo"] for item in log_pulls] == [True, True]
    assert log_pulls[0]["remote_dir"] == "~/scratch/arrow-ai-csci2470-data/logs"
    assert log_pulls[0]["local_dir"] == OSCAR_LOGS_LOCAL_DIR
    followed["on_tick"]()
    assert log_pulls[-1]["echo"] is False


def test_oscar_logs_help_mentions_all_jobs_and_verbose() -> None:
    res = CliRunner().invoke(app, ["oscar-logs", "--help"])
    assert res.exit_code == 0, res.output
    assert "--verbose" in res.output
    assert "every cached sbatch job" in res.output
    assert "outputs/oscar-logs" in res.output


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
    monkeypatch.setattr("cyber_steering.cli.remote_uname_machine", lambda host, **_kwargs: "x86_64")
    monkeypatch.setattr("cyber_steering.evaluations.sandbox.image_exists", lambda tag: True)
    monkeypatch.setattr(
        "cyber_steering.evaluations.sandbox.local_image_platform", lambda tag: "linux/amd64"
    )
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
