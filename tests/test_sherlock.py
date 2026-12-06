from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from cyber_steering.cli import app
from cyber_steering.cluster import resolve_cluster_config, resolve_model_id
from cyber_steering.eval_config import load_eval_config
from cyber_steering.evaluations.apptainer_image import build_apptainer_sbatch_script
from cyber_steering.evaluations.fully_remote import build_remote_eval_command
from cyber_steering.oscar import (
    OscarBaseConfig,
    build_sbatch_script,
    dedupe_oscar_jobs,
    follow_oscar_job,
    resolve_oscar_job,
)
from cyber_steering.oscar_setup import RemoteLayout, _submit_batch, prepare_oscar_env

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "configs/evals/qwen3_5_4b_bc_bc1.yaml"
TRAIN = "configs/training/qwen35_4b_bc1.yaml"


@pytest.fixture(autouse=True)
def sherlock_ssh_user(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert cmd == ["ssh", "-G", "sherlock"]
        return subprocess.CompletedProcess(
            cmd, 0, "user fsiddiqu\nhostname login.sherlock.stanford.edu\n", ""
        )

    monkeypatch.setattr("cyber_steering.cluster.subprocess.run", fake_run)


def test_shared_yaml_resolves_sherlock_layout_and_managed_model() -> None:
    source = load_eval_config(EVAL)
    cfg = resolve_cluster_config(source.oscar, "sherlock")
    assert cfg.host == "sherlock"
    assert cfg.mode == "sbatch"
    assert cfg.partition == "willhies"
    assert cfg.remote_project_dir == "/home/users/fsiddiqu/arrow-ai-csci2470"
    assert cfg.remote_data_dir == "/scratch/users/fsiddiqu/arrow-ai-csci2470-data"
    assert cfg.remote_venv == "/home/users/fsiddiqu/arrow-ai-csci2470/.venv"
    assert resolve_model_id(source.model.id, source.oscar.remote_data_dir, cfg.remote_data_dir) == (
        "/scratch/users/fsiddiqu/arrow-ai-csci2470-data/models/qwen3.5-4b-bc-bc1"
    )
    assert (
        resolve_model_id("Qwen/Qwen3-4B", source.oscar.remote_data_dir, cfg.remote_data_dir)
        == "Qwen/Qwen3-4B"
    )
    assert resolve_cluster_config(source.oscar, "oscar") == source.oscar


def test_sherlock_batch_scripts_request_appropriate_resources() -> None:
    cfg = resolve_cluster_config(OscarBaseConfig(mode="sbatch"), "sherlock")
    script = build_sbatch_script(
        "python -m cyber_steering.cli train cfg.yaml", cfg, job_name="train"
    )
    assert "#SBATCH --partition=willhies" in script
    assert "#SBATCH --gpus=1" in script
    assert "#SBATCH --gres=" not in script
    assert "export HF_HOME=/scratch/users/fsiddiqu/arrow-ai-csci2470-data/hf_cache" in script
    assert (
        "export HF_HUB_CACHE=/scratch/users/fsiddiqu/arrow-ai-csci2470-data/hf_cache/hub"
        in script
    )
    assert (
        "export HUGGINGFACE_HUB_CACHE=/scratch/users/fsiddiqu/arrow-ai-csci2470-data/hf_cache/hub"
        in script
    )
    assert (
        "export TRANSFORMERS_CACHE=/scratch/users/fsiddiqu/arrow-ai-csci2470-data/hf_cache/hub"
        in script
    )
    cpu = build_apptainer_sbatch_script(
        tar_path=f"{cfg.remote_data_dir}/image.tar",
        sif_path=f"{cfg.remote_data_dir}/image.sif",
        partition="normal",
    )
    assert "#SBATCH --partition=normal" in cpu
    assert "#SBATCH --gpus" not in cpu


def test_sherlock_setup_job_uses_owner_priority(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = resolve_cluster_config(OscarBaseConfig(mode="sbatch"), "sherlock")
    sent: dict[str, str] = {}

    def fake_ssh(
        _host: str, _sock: Any, command: str, *, stdin: str
    ) -> subprocess.CompletedProcess[str]:
        sent.update(command=command, script=stdin)
        return subprocess.CompletedProcess(["ssh"], 0, "123\n", "")

    monkeypatch.setattr("cyber_steering.oscar_setup._ssh_run", fake_ssh)
    script = tmp_path / "setup.sbatch"
    script.write_text("#!/bin/bash\n#SBATCH --partition=batch\n", encoding="utf-8")
    layout = RemoteLayout(
        cfg.remote_project_dir,
        cfg.remote_data_dir,
        cfg.remote_venv,
        (),
        False,
        "none",
        "",
        "none",
        "",
    )
    assert _submit_batch(cfg, None, layout, script, "setup-vllm-env", []) == "123"
    assert "--partition=willhies --qos=high_p" in sent["command"]
    assert "CLUSTER=sherlock" in sent["command"]
    assert cfg.remote_data_dir + "/logs" in sent["command"]

    assert _submit_batch(cfg, None, layout, script, "setup-train-env", []) == "123"
    assert "--partition=willhies --qos=high_p" in sent["command"]

    assert _submit_batch(cfg, None, layout, script, "download-hf-model", []) == "123"
    assert "--partition=normal" in sent["command"]
    assert "--qos=high_p" not in sent["command"]


def test_sherlock_setup_progress_uses_cluster_prefix(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = resolve_cluster_config(OscarBaseConfig(mode="sbatch"), "sherlock")
    layout = RemoteLayout(
        cfg.remote_project_dir, cfg.remote_data_dir, cfg.remote_venv,
        (), False, "cached", "", "none", "",
    )
    monkeypatch.setattr("cyber_steering.oscar_setup._probe", lambda *_a, **_k: layout)
    monkeypatch.setattr("cyber_steering.oscar_setup._run_batch_script", lambda *_a, **_k: None)
    prepare_oscar_env(
        cfg, None, kind="eval", model_id="Qwen/Qwen3-4B",
        local_root=ROOT,
    )
    output = capsys.readouterr().out
    assert "[sherlock] remote directories already exist" in output
    assert "[sherlock] venv missing" in output
    assert "[sherlock] venv ready" in output
    assert "[oscar]" not in output


def test_sherlock_job_wait_uses_cluster_prefix(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        "cyber_steering.oscar.get_oscar_job_state", lambda *_a, **_k: ("COMPLETED", "0:0")
    )
    monkeypatch.setattr(
        "cyber_steering.oscar.subprocess.run",
        lambda *_a, **_k: subprocess.CompletedProcess([], 0, "", ""),
    )
    assert follow_oscar_job(
        "sherlock", "54866832", "/tmp/setup.log", cluster="sherlock",
        detach_on_interrupt=False,
    ) == 0
    output = capsys.readouterr().out
    assert "[sherlock] Waiting for setup job 54866832" in output
    assert "[sherlock] Job 54866832: COMPLETED" in output
    assert "[oscar]" not in output


def test_sherlock_cli_train_and_reject_interact(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_run(cfg: OscarBaseConfig, command: str, **_kwargs: Any) -> int:
        captured.update(cfg=cfg, command=command)
        return 0

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr("cyber_steering.cli.run_on_oscar", fake_run)
    runner = CliRunner()
    result = runner.invoke(app, ["train", TRAIN, "--sherlock"])
    assert result.exit_code == 0, result.output
    assert captured["cfg"].cluster == "sherlock"
    assert captured["cfg"].mode == "sbatch"
    assert captured["cfg"].partition == "willhies"
    assert "/scratch/users/fsiddiqu/arrow-ai-csci2470-data/models/" in captured["command"]
    rejected = runner.invoke(app, ["eval", str(EVAL), "--sherlock", "--oscar-mode", "interact"])
    assert rejected.exit_code != 0
    assert "Sherlock does not support interact" in rejected.output

    override = runner.invoke(
        app, ["train", TRAIN, "--sherlock", "--cluster-partition", "gpu"]
    )
    assert override.exit_code == 0, override.output
    assert captured["cfg"].partition == "gpu"


def test_remote_eval_carries_resolved_model_id() -> None:
    cmd = build_remote_eval_command(
        "configs/evals/model.yaml",
        limit=None,
        suites=None,
        harness=None,
        containers=None,
        concurrency=None,
        baseline=None,
        resume=None,
        run_dir="/scratch/users/fsiddiqu/run",
        use_apptainer=False,
        model_id="/scratch/users/fsiddiqu/arrow-ai-csci2470-data/models/model",
    )
    assert "--model-id /scratch/users/fsiddiqu/arrow-ai-csci2470-data/models/model" in cmd


def test_sherlock_fully_remote_uses_selected_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_launch(cfg: Any, **_kwargs: Any) -> int:
        captured["cfg"] = cfg
        return 0

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr("cyber_steering.cli.launch_fully_remote_eval", fake_launch)
    result = CliRunner().invoke(app, ["eval", str(EVAL), "--sherlock", "--fully-remote"])
    assert result.exit_code == 0, result.output
    cfg = captured["cfg"]
    assert cfg.oscar.mode == "sbatch"
    assert cfg.oscar.host == "sherlock"
    assert cfg.oscar.partition == "willhies"
    assert cfg.model.id.startswith("/scratch/users/fsiddiqu/arrow-ai-csci2470-data/models/")
    assert cfg.docker.image == "arrow-redcode-eval:sherlock"
    assert cfg.docker.auto_build is False


def test_sherlock_ignores_cluster_feature(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_launch(cfg: Any, **_kwargs: Any) -> int:
        captured["cfg"] = cfg
        return 0

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr("cyber_steering.cli.launch_fully_remote_eval", fake_launch)
    result = CliRunner().invoke(
        app,
        [
            "eval",
            str(EVAL),
            "--sherlock",
            "--fully-remote",
            "--cluster-feature",
            "a5000|a5500|geforce3090",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "ignoring cluster feature a5000|a5500|geforce3090" in result.output
    assert captured["cfg"].oscar.feature is None


def test_same_slurm_id_is_scoped_by_host(tmp_path: Path) -> None:
    jobs = [
        {"host": "oscar", "job_id": "123", "log_path": "~/scratch/data/logs/o.log"},
        {
            "host": "sherlock",
            "job_id": "123",
            "log_path": "/scratch/users/fsiddiqu/data/logs/s.log",
        },
    ]
    assert len(dedupe_oscar_jobs(jobs)) == 2
    path = tmp_path / "jobs.json"
    import json

    path.write_text(json.dumps(jobs), encoding="utf-8")
    assert resolve_oscar_job("123", host="sherlock", jobs_path=path) == jobs[1]
    assert resolve_oscar_job("123", host="oscar", jobs_path=path) == jobs[0]


def test_generic_logs_requires_cluster_for_duplicate_job_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "cyber_steering.cli.load_oscar_jobs",
        lambda: [
            {"host": "oscar", "job_id": "123"},
            {"host": "sherlock", "job_id": "123"},
        ],
    )
    result = CliRunner().invoke(app, ["cluster-logs", "123"])
    assert result.exit_code != 0
    assert "multiple hosts" in result.output


def test_sherlock_log_and_result_sync_use_recorded_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job = {
        "host": "sherlock",
        "job_id": "321",
        "log_path": "/scratch/users/fsiddiqu/arrow-ai-csci2470-data/logs/eval-321.log",
        "results_remote": "/scratch/users/fsiddiqu/arrow-ai-csci2470-data/evals/run",
        "results_local": "/tmp/evals/run",
    }
    captured: dict[str, Any] = {}
    monkeypatch.setattr("cyber_steering.cli.load_oscar_jobs", lambda: [job])
    monkeypatch.setattr(
        "cyber_steering.cli.start_control_master", lambda _host, **_kwargs: None
    )
    monkeypatch.setattr("cyber_steering.cli.close_control_master", lambda _host, _sock: None)

    def pull_results(cfg: OscarBaseConfig, **kwargs: Any) -> None:
        captured["results"] = (cfg.host, kwargs["remote_dir"])

    def pull_logs(cfg: OscarBaseConfig, **kwargs: Any) -> None:
        captured["logs"] = (cfg.host, kwargs["remote_dir"], kwargs["local_dir"])

    def follow(host: str, _job_id: str, log_path: str, **_kwargs: Any) -> int:
        captured["follow"] = (host, log_path)
        captured["follow_cluster"] = _kwargs["cluster"]
        return 0

    monkeypatch.setattr("cyber_steering.cli.pull_from_oscar", pull_results)
    monkeypatch.setattr("cyber_steering.cli.pull_oscar_logs_dir", pull_logs)
    monkeypatch.setattr("cyber_steering.cli.follow_oscar_job", follow)
    result = CliRunner().invoke(app, ["--sherlock", "cluster-logs", "--verbose"])
    assert result.exit_code == 0, result.output
    assert captured["results"] == ("sherlock", job["results_remote"])
    assert captured["logs"] == (
        "sherlock",
        "/scratch/users/fsiddiqu/arrow-ai-csci2470-data/logs",
        Path("outputs/oscar-logs/sherlock"),
    )
    assert captured["follow"] == ("sherlock", job["log_path"])
    assert captured["follow_cluster"] == "sherlock"
