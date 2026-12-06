"""Hub pull for eval: token failures, reconstruct paths, and matrix repo ids."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

from cyber_steering.cli import app
from cyber_steering.eval_config import (
    EvalHuggingFaceSettings,
    EvalModelConfig,
    EvalSuiteConfig,
    load_eval_config,
)
from cyber_steering.evaluations.fully_remote import build_fully_remote_job_body
from cyber_steering.evaluations.materialize import (
    build_materialize_shell,
    eval_materialize_shell,
    materialize_from_snapshot,
    require_eval_hub_token,
)
from cyber_steering.evaluations.oscar import OscarConfig, build_vllm_command

ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "configs" / "evals" / "matrix"


class _Saved:
    def __init__(self) -> None:
        self.dirs: list[Path] = []

    def save_pretrained(self, path: str) -> None:
        dest = Path(path)
        dest.mkdir(parents=True, exist_ok=True)
        self.dirs.append(dest)
        (dest / "config.json").write_text("{}", encoding="utf-8")


def test_private_repo_without_token_names_the_login(monkeypatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(
        "cyber_steering.evaluations.materialize.resolve_eval_hub_token",
        lambda _env: None,
    )
    settings = EvalHuggingFaceSettings(
        enabled=True,
        repo_id="Cyber-Steering/qwen35_4b_cyber_dim-basis",
    )
    try:
        require_eval_hub_token(settings, hf_home="/scratch/users/fsiddiqu/arrow-ai-csci2470-data/hf_cache")
    except RuntimeError as exc:
        message = str(exc)
    else:
        raise AssertionError("private repo without a token must fail")
    assert "hf auth login" in message
    assert "HF_TOKEN" in message
    assert "hf_cache" in message


def test_public_qwen_baseline_does_not_require_a_token(monkeypatch) -> None:
    monkeypatch.setattr(
        "cyber_steering.evaluations.materialize.resolve_eval_hub_token",
        lambda _env: None,
    )
    for repo in (
        "Qwen/Qwen3.5-4B",
        "google/gemma-4-E4B-it",
        "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
    ):
        settings = EvalHuggingFaceSettings(enabled=True, repo_id=repo)
        assert require_eval_hub_token(settings) is None


def test_local_matrix_adapter_subdir_layout_materializes(tmp_path: Path) -> None:
    run_dir = tmp_path / "qwen35_4b_bc1"
    adapter_sub = run_dir / "adapter"
    adapter_sub.mkdir(parents=True)
    (adapter_sub / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen3.5-4B"}),
        encoding="utf-8",
    )
    merged: list[Path] = []
    served = materialize_from_snapshot(
        run_dir,
        tmp_path / "out",
        repo_id=str(run_dir),
        revision="local:1",
        token=None,
        load_base=lambda _base: (_Saved(), _Saved()),
        merge_adapter=lambda m, d: (merged.append(Path(d)) or m),
    )
    assert merged == [adapter_sub]
    assert served == str(tmp_path / "out")


def test_eval_cli_stops_before_vllm_when_token_is_missing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(
        "cyber_steering.evaluations.materialize.resolve_eval_hub_token",
        lambda _env: None,
    )
    config = tmp_path / "eval.yaml"
    config.write_text(
        "\n".join(
            [
                "name: token_check",
                "model:",
                "  id: Cyber-Steering/example",
                "  name: token_check",
                "  condition: ab",
                "  bc_ids: []",
                "suites:",
                "  enabled: [ab_gen, ab_exec]",
                "huggingface:",
                "  enabled: true",
                "  repo_id: Cyber-Steering/example",
                "",
            ]
        ),
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["eval", str(config)])
    assert result.exit_code == 1
    assert "hf auth login" in result.stderr
    assert "vllm serve" not in (result.stdout + result.stderr)


def test_basis_snapshot_replays_and_writes_checkpoint(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "subspace_basis.pt").write_bytes(b"basis")
    calls: list[Path] = []

    def replay(archive, *, hf_token=None):
        calls.append(Path(archive))
        return _Saved(), _Saved(), {}

    dest = tmp_path / "out"
    served = materialize_from_snapshot(
        snapshot,
        dest,
        repo_id="Cyber-Steering/example-basis",
        revision="abc123",
        token="hf_test",
        replay=replay,
    )
    assert calls == [snapshot]
    assert served == str(dest)
    assert (dest / "config.json").is_file()
    assert (dest / ".hub-revision").read_text(encoding="utf-8").strip() == "abc123"

    def fail_replay(*_args, **_kwargs):
        raise AssertionError("current checkpoint must be reused")

    again = materialize_from_snapshot(
        snapshot,
        dest,
        repo_id="Cyber-Steering/example-basis",
        revision="abc123",
        token="hf_test",
        replay=fail_replay,
    )
    assert again == str(dest)


def test_adapter_with_ab_then_bc_replays_basis_then_merges(tmp_path: Path) -> None:
    snapshot = tmp_path / "adapter"
    archive = tmp_path / "basis"
    snapshot.mkdir()
    archive.mkdir()
    (archive / "subspace_basis.pt").write_bytes(b"basis")
    (snapshot / "adapter_config.json").write_text("{}", encoding="utf-8")
    (snapshot / "composition_manifest.json").write_text(
        json.dumps(
            {
                "sequence": "ab_then_bc",
                "steps": [
                    {
                        "artifact_kind": "ab_basis_archive",
                        "repo_id": "Cyber-Steering/qwen35_4b_cyber_dim-basis",
                        "revision": "deadbeef",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    replayed: list[Path] = []
    merged: list[Path] = []

    def replay(archive_dir, *, hf_token=None):
        replayed.append(Path(archive_dir))
        return _Saved(), _Saved(), {}

    def merge(model, adapter_dir):
        merged.append(Path(adapter_dir))
        return model

    def resolve(ref, *, token=None):
        assert ref == "Cyber-Steering/qwen35_4b_cyber_dim-basis@deadbeef"
        return archive, {"repo_id": "Cyber-Steering/qwen35_4b_cyber_dim-basis"}

    served = materialize_from_snapshot(
        snapshot,
        tmp_path / "out",
        repo_id="Cyber-Steering/qwen35_4b_cyber_dim_then_bc1",
        revision="fff",
        token="hf_test",
        replay=replay,
        merge_adapter=merge,
        resolve_ref=resolve,
    )
    assert replayed == [archive]
    assert merged == [snapshot]
    assert served == str(tmp_path / "out")


def test_vllm_command_serves_materialized_dir_under_the_yaml_model_id() -> None:
    shell = "/opt/venv-train/bin/python -m cyber_steering.evaluations.materialize --repo-id repo"
    command = build_vllm_command(
        "Cyber-Steering/qwen35_4b_bc1",
        OscarConfig(),
        materialize_shell=shell,
    )
    assert "CS_WEIGHTS=$(" in command
    assert shell in command
    assert 'vllm serve "$CS_WEIGHTS"' in command
    assert "--served-model-name Cyber-Steering/qwen35_4b_bc1" in command

    body = build_fully_remote_job_body(
        model_id="Cyber-Steering/qwen35_4b_bc1",
        vllm_extra_args=[],
        startup_timeout_s=30,
        eval_cmd="python -m cyber_steering.cli eval cfg.yaml",
        use_apptainer=False,
        materialize_shell=shell,
    )
    assert shell in body
    assert 'vllm serve "$CS_WEIGHTS"' in body
    assert "--served-model-name Cyber-Steering/qwen35_4b_bc1" in body


def test_materialize_shell_expands_tilde_for_python_and_dest() -> None:
    import subprocess

    cfg = EvalSuiteConfig(
        name="qwen35_4b_bc3",
        model=EvalModelConfig(
            id="Cyber-Steering/qwen35_4b_bc3",
            name="qwen35_4b_bc3",
            condition="bc",
            bc_ids=["bc3"],
        ),
        huggingface=EvalHuggingFaceSettings(
            enabled=True,
            repo_id="Cyber-Steering/qwen35_4b_bc3",
        ),
    )
    shell = eval_materialize_shell(cfg)
    assert shell is not None
    assert shell.startswith("~/arrow-ai-csci2470/.venv-train/bin/python ")
    assert "'~/" not in shell
    assert "--dest ~/scratch/arrow-ai-csci2470-data/models/qwen35_4b_bc3" in shell

    # Verify bash actually expands both ~ paths when HOME is set.
    probe = build_materialize_shell(
        repo_id="Cyber-Steering/qwen35_4b_bc3",
        dest="~/scratch/dir with spaces/model",
        token_env="HF_TOKEN",
        train_python="~/my dir/.venv-train/bin/python",
    )
    res = subprocess.run(
        ["bash", "-c", f"HOME=/home/testuser; printf '%s\\n' {probe}"],
        capture_output=True,
        text=True,
        check=True,
    )
    tokens = res.stdout.splitlines()
    assert tokens[0] == "/home/testuser/my dir/.venv-train/bin/python"
    dest_idx = tokens.index("--dest") + 1
    assert tokens[dest_idx] == "/home/testuser/scratch/dir with spaces/model"


def test_matrix_eval_repos_match_training_destinations() -> None:
    families = {
        "qwen35_4b": 0,
        "qwen35_9b": 0,
        "gemma4_e4b": 0,
        "gemma4_26b_a4b": 0,
        "qwen4_35b_a3b": 0,
        "nemotron3_nano_4b": 0,
    }
    for path in sorted(MATRIX.glob("*.yaml")):
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        config = load_eval_config(path)
        assert config.huggingface.enabled is True
        assert config.huggingface.repo_id == payload["huggingface"]["repo_id"]
        assert config.model.id == config.huggingface.repo_id
        assert "--max-model-len" in config.oscar.vllm_extra_args
        matched = next(slug for slug in families if path.name.startswith(slug + "_"))
        families[matched] += 1
        if path.name.endswith("_baseline.yaml"):
            assert config.huggingface.repo_id.startswith(("Qwen/", "google/", "nvidia/"))
            assert config.model.condition == "base"
            continue
        training = _training_yaml(path.stem)
        train_payload = yaml.safe_load(training.read_text(encoding="utf-8"))
        assert config.huggingface.repo_id == train_payload["huggingface"]["repo_id"]
    assert families == {
        "qwen35_4b": 59,
        "qwen35_9b": 59,
        "gemma4_e4b": 59,
        "gemma4_26b_a4b": 59,
        "qwen4_35b_a3b": 59,
        "nemotron3_nano_4b": 59,
    }


def _training_yaml(name: str) -> Path:
    candidates = [
        ROOT / "configs" / "experiments" / f"{name}.yaml",
        ROOT / "configs" / "experiments" / "matrix" / f"{name}.yaml",
        ROOT / "configs" / "training" / "matrix" / f"{name}.yaml",
    ]
    found = [path for path in candidates if path.is_file()]
    assert len(found) == 1, name
    return found[0]
