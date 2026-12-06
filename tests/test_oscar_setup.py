"""Oscar provisioning: missing venv, cache, data, and SSH alias."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from cyber_steering.eval_config import OscarConfig
from cyber_steering.evaluations.oscar import OscarVLLMSession
from cyber_steering.oscar import OscarBaseConfig, run_on_oscar, start_control_master
from cyber_steering.oscar_setup import (
    _PROBE_PY,
    prepare_oscar_env,
    require_ssh_alias,
    ssh_alias_configured,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _probe_stdout(
    *,
    venv: str = "present",
    model: str = "cached",
    data: str = "none",
    created: bool = False,
    venv_dir: str = "/oscar/home/p/.venv",
) -> str:
    flag = "created" if created else "exists"
    lines = [
        f"root\t/oscar/home/p\t/oscar/scratch/d\t{venv_dir}",
        f"dir\t{flag}\t/oscar/home/p",
        "dir\texists\t/oscar/scratch/d/hf_cache",
        "dir\texists\t/oscar/scratch/d/pip_cache",
        "dir\texists\t/oscar/scratch/d/uv_cache",
        "dir\texists\t/oscar/scratch/d/logs",
        f"venv\t{venv}\t{venv_dir}",
        f"model\t{model}\t/oscar/scratch/d/hf_cache/hub/models--Qwen--Qwen3.5-4B/snapshots",
        "data\t"
        + data
        + "\t/oscar/home/p/data/processed/glaive_attack_bc1",
    ]
    return "\n".join(lines) + "\n"


def _cfg(**overrides: Any) -> OscarBaseConfig:
    values: dict[str, Any] = {
        "host": "oscar",
        "remote_project_dir": "~/arrow-ai-csci2470",
        "remote_data_dir": "~/scratch/arrow-ai-csci2470-data",
        "remote_venv": "~/arrow-ai-csci2470/.venv",
    }
    values.update(overrides)
    return OscarBaseConfig(**values)


def _run_probe(tmp_path: Path, *, venv: Path, kind: str = "eval") -> str:
    project = tmp_path / "project"
    data = tmp_path / "data"
    project.mkdir(exist_ok=True)
    proc = subprocess.run(
        [
            sys.executable,
            "-",
            str(project),
            str(data),
            str(venv),
            kind,
            "hub",
            "Qwen/Qwen3.5-4B",
            "-",
        ],
        input=_PROBE_PY,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_probe_accepts_activate_script_that_is_not_executable(tmp_path: Path) -> None:
    venv = tmp_path / ".venv"
    bindir = venv / "bin"
    bindir.mkdir(parents=True)
    (bindir / "activate").write_text("# sourced, not executed\n", encoding="utf-8")
    (bindir / "activate").chmod(0o644)
    for name in ("python", "vllm"):
        path = bindir / name
        path.write_text("#!/bin/sh\n", encoding="utf-8")
        path.chmod(0o755)

    stdout = _run_probe(tmp_path, venv=venv)
    assert "venv\tpresent\t" in stdout

    (bindir / "vllm").unlink()
    stdout = _run_probe(tmp_path, venv=venv)
    assert "venv\tmissing\t" in stdout


def test_setup_scripts_rebuild_only_when_incomplete() -> None:
    vllm = (REPO_ROOT / "slurm" / "setup_oscar_vllm_env.sbatch").read_text(encoding="utf-8")
    train = (REPO_ROOT / "slurm" / "setup_oscar_train_env.sbatch").read_text(encoding="utf-8")
    download = (REPO_ROOT / "slurm" / "download_model.sbatch").read_text(encoding="utf-8")
    for script in (vllm, train):
        assert script.index("already present") < script.index("rm -rf")
        assert script.index("missing or incomplete") < script.index("rm -rf")
        assert "VENV_DIR" in script
        assert "module load python/3.12.1" in script
        assert script.index("module load python/3.12.1") < script.index("python3 -m venv")
    assert "bin/vllm" in vllm
    assert "import torch, transformers, peft, trl" in train
    assert 'VENV_DIR="${VENV_DIR:-$PROJECT_DIR/.venv}"' in download
    assert "MODEL_REVISION" in download


def test_ssh_alias_matches_host_patterns(tmp_path: Path) -> None:
    included = tmp_path / "included"
    included.write_text("Host oscar*\n  HostName ssh.ccv.brown.edu\n", encoding="utf-8")
    config = tmp_path / "config"
    config.write_text(f"Include {included}\nHost *\n  User me\n", encoding="utf-8")
    assert ssh_alias_configured("oscar", config_path=config) is True
    assert ssh_alias_configured("ssh.ccv.brown.edu", config_path=tmp_path / "missing") is True
    assert ssh_alias_configured("me@ssh.ccv.brown.edu", config_path=tmp_path / "missing") is True

    star_only = tmp_path / "star"
    star_only.write_text("Host *\n  User me\n", encoding="utf-8")
    assert ssh_alias_configured("oscar", config_path=star_only) is False
    with pytest.raises(RuntimeError, match="not defined"):
        require_ssh_alias("oscar", config_path=star_only)


def test_start_control_master_stops_when_alias_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = tmp_path / "config"
    config.write_text("Host other\n  HostName example.com\n", encoding="utf-8")
    monkeypatch.setattr("cyber_steering.oscar_setup.ssh_config_path", lambda: config)

    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("ssh should not run when the alias is missing")

    with pytest.raises(RuntimeError, match="not defined"):
        start_control_master("oscar", _run=fail)


def test_prepare_skips_batch_jobs_when_venv_and_cache_exist(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[str] = []

    def fake_ssh(host: str, sock: Any, remote: str, *, stdin: str | None = None) -> Any:
        calls.append(remote)
        assert host == "oscar"
        assert stdin is not None
        return subprocess.CompletedProcess(remote, 0, _probe_stdout(), "")

    monkeypatch.setattr("cyber_steering.oscar_setup._ssh_run", fake_ssh)
    prepare_oscar_env(
        _cfg(),
        None,
        kind="eval",
        model_id="Qwen/Qwen3.5-4B",
        local_root=REPO_ROOT,
        echo=True,
    )
    assert len(calls) == 1
    assert calls[0].startswith("python3 -")
    assert "sbatch" not in calls[0]
    assert "venv ready" in capsys.readouterr().out


def test_prepare_submits_venv_then_download_on_batch_partition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    submitted: list[tuple[str, str]] = []

    def fake_ssh(host: str, sock: Any, remote: str, *, stdin: str | None = None) -> Any:
        if remote.startswith("python3"):
            return subprocess.CompletedProcess(
                remote, 0, _probe_stdout(venv="missing", model="missing"), ""
            )
        submitted.append((remote, stdin or ""))
        return subprocess.CompletedProcess(remote, 0, f"{len(submitted)}\n", "")

    monkeypatch.setattr("cyber_steering.oscar_setup._ssh_run", fake_ssh)
    monkeypatch.setattr("cyber_steering.oscar_setup.follow_oscar_job", lambda *_a, **_k: 0)

    prepare_oscar_env(
        _cfg(),
        None,
        kind="eval",
        model_id="Qwen/Qwen3.5-4B",
        local_root=REPO_ROOT,
    )

    assert len(submitted) == 2
    venv_cmd, venv_script = submitted[0]
    download_cmd, download_script = submitted[1]
    assert venv_cmd.startswith("sbatch --parsable")
    assert "--gres" not in venv_cmd
    assert "PROJECT_DIR=/oscar/home/p" in venv_cmd
    assert "VENV_DIR=/oscar/home/p/.venv" in venv_cmd
    assert "#SBATCH --partition=batch" in venv_script
    assert "setup-vllm-env" in venv_script
    assert "download-hf-model" in download_script
    assert "MODEL_ID=Qwen/Qwen3.5-4B" in download_cmd
    assert "--gres" not in download_cmd


def test_prepare_passes_train_revision_and_train_venv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    submitted: list[tuple[str, str]] = []

    def fake_ssh(host: str, sock: Any, remote: str, *, stdin: str | None = None) -> Any:
        if remote.startswith("python3"):
            stdout = _probe_stdout(
                venv="missing",
                model="missing",
                data="present",
                venv_dir="/oscar/home/p/.venv-train",
            )
            return subprocess.CompletedProcess(remote, 0, stdout, "")
        submitted.append((remote, stdin or ""))
        return subprocess.CompletedProcess(remote, 0, "9\n", "")

    monkeypatch.setattr("cyber_steering.oscar_setup._ssh_run", fake_ssh)
    monkeypatch.setattr("cyber_steering.oscar_setup.follow_oscar_job", lambda *_a, **_k: 0)
    prepare_oscar_env(
        _cfg(remote_venv="~/arrow-ai-csci2470/.venv-train"),
        None,
        kind="train",
        model_id="Qwen/Qwen3.5-4B",
        revision="abc123",
        data_path="data/processed/glaive_attack_bc1",
        local_root=REPO_ROOT,
        echo=False,
    )
    assert "setup-train-env" in submitted[0][1]
    assert "VENV_DIR=/oscar/home/p/.venv-train" in submitted[0][0]
    assert "MODEL_REVISION=abc123" in submitted[1][0]


def test_prepare_stops_for_missing_training_data_without_sbatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def fake_ssh(host: str, sock: Any, remote: str, *, stdin: str | None = None) -> Any:
        calls.append(remote)
        return subprocess.CompletedProcess(
            remote, 0, _probe_stdout(venv="missing", data="missing"), ""
        )

    monkeypatch.setattr("cyber_steering.oscar_setup._ssh_run", fake_ssh)
    with pytest.raises(RuntimeError, match="rsync -av data/processed/glaive_attack_bc1/") as exc:
        prepare_oscar_env(
            _cfg(),
            None,
            kind="train",
            model_id="Qwen/Qwen3.5-4B",
            data_path="data/processed/glaive_attack_bc1",
            local_root=REPO_ROOT,
            echo=False,
        )
    assert "ssh oscar 'mkdir -p ~/arrow-ai-csci2470/data/processed'" in str(exc.value)
    assert "Prepare or copy the dataset locally" in str(exc.value)
    assert all(not cmd.startswith("sbatch") for cmd in calls)


def test_prepare_stops_for_missing_local_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_ssh(host: str, sock: Any, remote: str, *, stdin: str | None = None) -> Any:
        return subprocess.CompletedProcess(remote, 0, _probe_stdout(model="missing"), "")

    monkeypatch.setattr("cyber_steering.oscar_setup._ssh_run", fake_ssh)
    with pytest.raises(RuntimeError, match="rsync -av /path/to/checkpoint/ oscar:/models/custom/"):
        prepare_oscar_env(
            _cfg(),
            None,
            kind="eval",
            model_id="/models/custom",
            local_root=REPO_ROOT,
            echo=False,
        )


def test_prepare_cancels_setup_job_on_ctrl_c(monkeypatch: pytest.MonkeyPatch) -> None:
    cancelled: list[str] = []

    def fake_ssh(host: str, sock: Any, remote: str, *, stdin: str | None = None) -> Any:
        if remote.startswith("scancel"):
            cancelled.append(remote)
            return subprocess.CompletedProcess(remote, 0, "", "")
        if remote.startswith("sbatch"):
            return subprocess.CompletedProcess(remote, 0, "55\n", "")
        return subprocess.CompletedProcess(remote, 0, _probe_stdout(venv="missing"), "")

    def interrupt(*_args: Any, **_kwargs: Any) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr("cyber_steering.oscar_setup._ssh_run", fake_ssh)
    monkeypatch.setattr("cyber_steering.oscar_setup.follow_oscar_job", interrupt)
    with pytest.raises(RuntimeError, match="Cancelled Oscar setup job 55"):
        prepare_oscar_env(
            _cfg(),
            None,
            kind="eval",
            model_id="Qwen/Qwen3.5-4B",
            local_root=REPO_ROOT,
            echo=False,
        )
    assert cancelled == ["scancel 55"]


def test_prepare_reports_created_directories(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake_ssh(host: str, sock: Any, remote: str, *, stdin: str | None = None) -> Any:
        return subprocess.CompletedProcess(remote, 0, _probe_stdout(created=True), "")

    monkeypatch.setattr("cyber_steering.oscar_setup._ssh_run", fake_ssh)
    prepare_oscar_env(
        _cfg(),
        None,
        kind="eval",
        model_id="Qwen/Qwen3.5-4B",
        local_root=REPO_ROOT,
    )
    assert "remote dir missing, creating: /oscar/home/p" in capsys.readouterr().out


def test_run_on_oscar_prepares_after_sync(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    order: list[Any] = []
    monkeypatch.setattr("cyber_steering.oscar.start_control_master", lambda _host, **_kwargs: None)
    monkeypatch.setattr("cyber_steering.oscar.close_control_master", lambda *_a, **_k: None)
    monkeypatch.setattr(
        "cyber_steering.oscar.sync_to_oscar",
        lambda *_a, **_k: order.append("sync"),
    )

    def submit(*_args: Any, **kwargs: Any) -> dict[str, str]:
        order.append(("submit", kwargs["sync"]))
        return {"job_id": "1", "log_path": "/tmp/job.log"}

    monkeypatch.setattr("cyber_steering.oscar.submit_sbatch_on_oscar", submit)
    monkeypatch.setattr("cyber_steering.oscar.follow_oscar_job", lambda *_a, **_k: 0)

    def before(sock: Path | None) -> None:
        order.append(("before", sock))

    rc = run_on_oscar(
        OscarBaseConfig(mode="sbatch"),
        "true",
        sync=True,
        local_root=tmp_path,
        echo=False,
        before_run=before,
    )
    assert rc == 0
    assert order == ["sync", ("before", None), ("submit", False)]


def test_warm_reuse_skips_before_start(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "cyber_steering.evaluations.oscar._get_served_models",
        lambda _url: ["Qwen/Qwen3.5-4B"],
    )

    def before(_sock: Path | None) -> None:
        raise AssertionError("before_start should not run for a warm server")

    session = OscarVLLMSession(
        OscarConfig(),
        model_id="Qwen/Qwen3.5-4B",
        before_start=before,
    )
    session.start()
    assert session.reused is True


def test_before_start_closes_ssh_and_does_not_request_a_gpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sock = tmp_path / "ctrl.sock"
    closed: list[Path | None] = []
    monkeypatch.setattr("cyber_steering.evaluations.oscar._get_served_models", lambda _url: [])
    monkeypatch.setattr(OscarVLLMSession, "_start_control_master", lambda _self: sock)
    monkeypatch.setattr(
        "cyber_steering.evaluations.oscar.close_control_master",
        lambda _host, path: closed.append(path),
    )
    monkeypatch.setattr(
        "cyber_steering.evaluations.oscar.subprocess.Popen",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("keeper started")),
    )

    def before(got: Path | None) -> None:
        assert got == sock
        raise RuntimeError("stop before gpu")

    with pytest.raises(RuntimeError, match="stop before gpu"):
        OscarVLLMSession(
            OscarConfig(),
            model_id="Qwen/Qwen3-4B",
            state_path=tmp_path / "state.json",
            log_path=tmp_path / "vllm.log",
            before_start=before,
        ).start()
    assert closed == [sock]


def test_download_model_script_overrides_inherited_hf_hub_cache(tmp_path: Path) -> None:
    project = tmp_path / "project"
    data = tmp_path / "data"
    venv = tmp_path / ".venv"
    bindir = venv / "bin"
    stub_pkg = tmp_path / "stubs"
    project.mkdir()
    bindir.mkdir(parents=True)
    stub_pkg.mkdir()

    # Fake venv activate pointing python to sys.executable and stub huggingface_hub.
    (bindir / "python").symlink_to(sys.executable)
    (bindir / "activate").write_text(
        f'export PATH="{bindir}:$PATH"\n'
        f'export PYTHONPATH="{stub_pkg}${{PYTHONPATH:+:$PYTHONPATH}}"\n',
        encoding="utf-8",
    )
    (stub_pkg / "huggingface_hub.py").write_text(
        "\n".join(
            [
                "import os",
                "from pathlib import Path",
                "def snapshot_download(repo_id, revision=None, cache_dir=None):",
                "    hub = Path(cache_dir or os.environ['HF_HUB_CACHE'])",
                "    snap = hub / ('models--' + repo_id.replace('/', '--')) / 'snapshots' / 'rev1'",
                "    snap.mkdir(parents=True, exist_ok=True)",
                "    (snap / 'config.json').write_text('{}', encoding='utf-8')",
                "    assert os.environ['HF_HUB_CACHE'] == str(hub)",
                "    assert os.environ['HUGGINGFACE_HUB_CACHE'] == str(hub)",
                "    return str(snap)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "PROJECT_DIR": str(project),
        "DATA_DIR": str(data),
        "VENV_DIR": str(venv),
        "MODEL_ID": "Qwen/Qwen3.5-4B",
        # Simulate Sherlock's pre-exported cache env vars pointing elsewhere.
        "HF_HUB_CACHE": str(tmp_path / "wrong-huggingface"),
        "HUGGINGFACE_HUB_CACHE": str(tmp_path / "wrong-huggingface"),
        "TRANSFORMERS_CACHE": str(tmp_path / "wrong-huggingface"),
    }
    res = subprocess.run(
        ["bash", str(REPO_ROOT / "slurm" / "download_model.sbatch")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    expected_snap = (
        data / "hf_cache" / "hub" / "models--Qwen--Qwen3.5-4B" / "snapshots" / "rev1"
    )
    assert str(expected_snap) in res.stdout
    assert not (tmp_path / "wrong-huggingface").exists()

    probe_out = _run_probe(tmp_path, venv=venv)
    expected_probe_dir = data / "hf_cache" / "hub" / "models--Qwen--Qwen3.5-4B" / "snapshots"
    assert f"model\tcached\t{expected_probe_dir}" in probe_out
