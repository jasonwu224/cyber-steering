from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from cyber_steering.cli import app
from cyber_steering.config import ExperimentConfig, load_experiment
from cyber_steering.oscar import OscarBaseConfig
from cyber_steering.provenance import (
    ENV_GIT_COMMIT,
    ENV_GIT_DIRTY,
    compute_bc_data_fingerprints,
    write_run_manifest,
)
from cyber_steering.runners.abliterate import AbliterationResult
from cyber_steering.sft_config import SftConfig
from cyber_steering.train_config import load_train_config, validate_train_invocation
from cyber_steering.training.huggingface import HUB_UPLOAD_EXIT_CODE, HubUploadError

ROOT = Path(__file__).parents[1]
BC_YAML = ROOT / "configs" / "training" / "qwen35_4b_bc1.yaml"
AB_YAML = ROOT / "configs" / "experiments" / "qwen35_4b_cyber_rdo.yaml"


def _write_ab_train_yaml(path: Path, **overrides: Any) -> Path:
    payload = yaml.safe_load(AB_YAML.read_text(encoding="utf-8"))
    payload["method"] = "ab"
    payload.update(overrides)
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def _write_bc_train_yaml(path: Path, *, include_method: bool = True, **overrides: Any) -> Path:
    payload = yaml.safe_load(BC_YAML.read_text(encoding="utf-8"))
    if include_method:
        payload["method"] = "bc"
    else:
        payload.pop("method", None)
    payload.update(overrides)
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_load_train_config_handles_legacy_bc_and_renamed_files(tmp_path: Path) -> None:
    legacy_bc = _write_bc_train_yaml(tmp_path / "totally_custom_name.yaml", include_method=False)
    cfg_bc = load_train_config(legacy_bc)
    assert isinstance(cfg_bc, SftConfig)
    assert cfg_bc.method == "bc"

    explicit_bc = _write_bc_train_yaml(tmp_path / "another_name.yaml", include_method=True)
    assert isinstance(load_train_config(explicit_bc), SftConfig)

    ab_file = _write_ab_train_yaml(tmp_path / "renamed_experiment.yaml")
    cfg_ab = load_train_config(ab_file)
    assert isinstance(cfg_ab, ExperimentConfig)
    assert cfg_ab.method == "ab"


def test_load_train_config_reads_training_yaml_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write_bc_train_yaml(tmp_path / "config.yaml")
    original = Path.read_text
    reads = []

    def track_read(file: Path, *args, **kwargs) -> str:
        reads.append(file)
        return original(file, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", track_read)
    load_train_config(path)
    assert reads.count(path) == 1


def test_load_train_config_rejects_unknown_method_and_schema_mismatch(tmp_path: Path) -> None:
    unknown = _write_bc_train_yaml(tmp_path / "unknown.yaml", method="rlhf")
    with pytest.raises(ValueError, match="Unsupported train config method"):
        load_train_config(unknown)

    ab_payload = yaml.safe_load(AB_YAML.read_text(encoding="utf-8"))
    ab_payload.pop("method", None)
    ab_without_method = tmp_path / "ab_no_method.yaml"
    ab_without_method.write_text(yaml.safe_dump(ab_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="method: ab"):
        load_train_config(ab_without_method)

    padded = _write_bc_train_yaml(tmp_path / "padded.yaml", method=" BC ")
    with pytest.raises(ValueError, match="Unsupported train config method"):
        load_train_config(padded)

    bc_with_ab_method = _write_bc_train_yaml(tmp_path / "mismatch.yaml", method="ab")
    with pytest.raises(ValueError):
        load_train_config(bc_with_ab_method)

    unsupported_intervention = _write_ab_train_yaml(
        tmp_path / "rco.yaml",
        intervention={
            "method": "rco",
            "mode": "weight_ortho",
            "subspace_rank": 2,
            "target_modules": ["o_proj"],
        },
    )
    with pytest.raises(ValueError, match="does not support intervention.method='rco'"):
        load_train_config(unsupported_intervention)


def test_validate_train_invocation_blocks_backend_incompatible_flags(tmp_path: Path) -> None:
    ab_cfg = load_train_config(_write_ab_train_yaml(tmp_path / "ab.yaml"))
    bc_cfg = load_train_config(_write_bc_train_yaml(tmp_path / "bc.yaml"))

    with pytest.raises(ValueError, match="--limit"):
        validate_train_invocation(ab_cfg, limit=10)
    with pytest.raises(ValueError, match="--max-steps"):
        validate_train_invocation(ab_cfg, max_steps=5)
    with pytest.raises(ValueError, match="--resume-from-checkpoint"):
        validate_train_invocation(ab_cfg, resume_from_checkpoint="ckpt-1")
    with pytest.raises(ValueError, match="--no-save-checkpoint"):
        validate_train_invocation(bc_cfg, save_checkpoint=False)

    ab_hf_cfg = load_train_config(
        _write_ab_train_yaml(tmp_path / "ab_hf.yaml", huggingface={"enabled": True})
    )
    with pytest.raises(ValueError, match="--no-save-checkpoint"):
        validate_train_invocation(ab_hf_cfg, save_checkpoint=False)


def test_cli_train_rejects_bad_ab_flags_before_cluster_submission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def fail_if_called(*args: Any, **kwargs: Any) -> int:
        nonlocal called
        called = True
        return 0

    monkeypatch.setattr("cyber_steering.cli.run_on_oscar", fail_if_called)
    ab_file = _write_ab_train_yaml(tmp_path / "ab.yaml")
    runner = CliRunner()
    res = runner.invoke(app, ["train", str(ab_file), "--oscar", "--limit", "50"])
    assert res.exit_code != 0
    assert "--limit" in res.output
    assert called is False


def test_cli_train_dispatches_ab_locally_and_on_cluster(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ab_file = _write_ab_train_yaml(tmp_path / "ab_run.yaml")
    local_captured: dict[str, Any] = {}

    def fake_run_abliteration(cfg: ExperimentConfig, **kwargs: Any) -> AbliterationResult:
        local_captured["cfg"] = cfg
        local_captured.update(kwargs)
        return AbliterationResult(
            experiment_name=cfg.name,
            method=cfg.intervention.method,
            mode=cfg.intervention.mode,
            run_dir=str(tmp_path / "out"),
            basis_path=str(tmp_path / "out" / "subspace_basis.pt"),
            checkpoint_dir=str(tmp_path / "out" / "checkpoint"),
            selected_layers=[0],
            modified_modules=["layers.0.o_proj"],
            orthogonalized_embedding=True,
            train_counts={"harmful": 2, "harmless": 2},
            val_counts={"harmful": 1, "harmless": 1},
            data_fingerprints={"prompts.csv": "abc"},
            metrics={
                "val_harmful_refusal_score_before": 1.0,
                "val_harmful_refusal_score_after": 0.1,
                "val_harmless_kl_after": 0.01,
            },
        )

    monkeypatch.setattr("cyber_steering.cli.run_abliteration", fake_run_abliteration)
    runner = CliRunner()
    res = runner.invoke(app, ["train", str(ab_file), "--output-dir", str(tmp_path / "out")])
    assert res.exit_code == 0, res.output
    assert local_captured["cfg"].name == "qwen35_4b_cyber_rdo"
    assert local_captured["exact_output_dir"] is True
    assert local_captured["save_checkpoint"] is True

    cluster_captured: dict[str, Any] = {}

    def fake_run_on_oscar(oscar_cfg: OscarBaseConfig, remote_cmd: str, **kwargs: Any) -> int:
        cluster_captured["oscar_cfg"] = oscar_cfg
        cluster_captured["remote_cmd"] = remote_cmd
        cluster_captured["kwargs"] = kwargs
        return 0

    monkeypatch.setattr("cyber_steering.cli.run_on_oscar", fake_run_on_oscar)
    monkeypatch.setattr("cyber_steering.cli.detect_git_state", lambda _root: ("feedface1234", True))
    res_cluster = runner.invoke(app, ["train", str(ab_file), "--oscar"])
    assert res_cluster.exit_code == 0, res_cluster.output
    remote_cmd: str = cluster_captured["remote_cmd"]
    assert f"{ENV_GIT_COMMIT}=feedface1234" in remote_cmd
    assert f"{ENV_GIT_DIRTY}=true" in remote_cmd
    assert "python -m cyber_steering.cli train" in remote_cmd
    assert (
        "--output-dir '~/scratch/arrow-ai-csci2470-data/models/qwen35_4b_cyber_rdo'" in remote_cmd
    )

    without_sync = runner.invoke(app, ["train", str(ab_file), "--oscar", "--no-sync"])
    assert without_sync.exit_code == 0, without_sync.output
    assert cluster_captured["kwargs"]["sync"] is False
    assert ENV_GIT_COMMIT not in cluster_captured["remote_cmd"]
    assert ENV_GIT_DIRTY not in cluster_captured["remote_cmd"]


def test_cli_train_surfaces_recognizable_exit_code_on_upload_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bc_file = _write_bc_train_yaml(tmp_path / "bc.yaml")

    def fake_run_sft(*args: Any, **kwargs: Any) -> Path:
        raise HubUploadError(
            "upload failed; local artifacts preserved",
            output_dir=tmp_path / "preserved",
            repo_id="Cyber-Steering/qwen35_4b_bc1",
        )

    monkeypatch.setattr("cyber_steering.cli.run_sft", fake_run_sft)
    runner = CliRunner()
    res = runner.invoke(app, ["train", str(bc_file)])
    assert res.exit_code == HUB_UPLOAD_EXIT_CODE
    assert "preserved" in res.output


def test_provenance_records_git_dirty_seeds_and_bc_fingerprints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "train.jsonl").write_text('{"messages": []}\n', encoding="utf-8")
    (data_dir / "validation.jsonl").write_text('{"messages": []}\n', encoding="utf-8")

    monkeypatch.setenv(ENV_GIT_COMMIT, "0123456789abcdef")
    monkeypatch.setenv(ENV_GIT_DIRTY, "true")

    bc_cfg = load_train_config(_write_bc_train_yaml(tmp_path / "bc.yaml"))
    fingerprints = compute_bc_data_fingerprints(data_dir)
    manifest_path = write_run_manifest(
        bc_cfg,
        tmp_path / "run_bc",
        method="bc",
        data_fingerprints=fingerprints,
        artifacts={"run_dir": str(tmp_path / "run_bc")},
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 2
    assert payload["method"] == "bc"
    assert payload["condition"] == bc_cfg.condition
    assert payload["git_commit"] == "0123456789abcdef"
    assert payload["git_dirty"] is True
    assert payload["base_model"] == {
        "id": "Qwen/Qwen3.5-4B",
        "revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    }
    assert payload["seeds"] == {"data_seed": 17}
    assert set(payload["data_fingerprints"]) == {"train.jsonl", "validation.jsonl"}
    assert payload["config"]["name"] == "qwen35_4b_bc1"


def test_prepare_keeps_composite_condition_without_claiming_a_backend(tmp_path: Path) -> None:
    config = load_experiment(ROOT / "configs/experiments/combination_matrix.yaml")
    payload = json.loads(write_run_manifest(config, tmp_path).read_text())
    assert payload["condition"] == "ab_then_bc"
    assert payload["experiment"]["sequence"] == payload["condition"]
    assert "config" not in payload
    assert "method" not in payload


@pytest.mark.parametrize(
    ("rel_path", "expected_cls"),
    [
        ("configs/experiments/qwen35_4b_cyber_dim.yaml", ExperimentConfig),
        ("configs/experiments/qwen35_4b_cyber_rdo.yaml", ExperimentConfig),
        ("configs/experiments/qwen35_9b_cyber_dim.yaml", ExperimentConfig),
        ("configs/experiments/qwen35_9b_cyber_rdo.yaml", ExperimentConfig),
        ("configs/experiments/qwen35_4b_general_dim.yaml", ExperimentConfig),
        ("configs/experiments/qwen35_4b_general_rdo.yaml", ExperimentConfig),
        ("configs/experiments/qwen35_9b_general_dim.yaml", ExperimentConfig),
        ("configs/experiments/qwen35_9b_general_rdo.yaml", ExperimentConfig),
        ("configs/training/qwen35_4b_bc1.yaml", SftConfig),
        ("configs/training/qwen35_4b_bc.yaml", SftConfig),
    ],
)
def test_all_concrete_train_configs_load_directly(
    rel_path: str, expected_cls: type[ExperimentConfig | SftConfig]
) -> None:
    cfg = load_train_config(ROOT / rel_path, root=ROOT)
    assert isinstance(cfg, expected_cls)
    validate_train_invocation(cfg)


def test_general_ab_configs_load_balanced_arditi_splits() -> None:
    from cyber_steering.datasets.prompts import load_contrastive_prompts

    arditi_dir = ROOT / "data" / "raw" / "arditi_refusal_direction" / "splits"
    if not (arditi_dir / "harmful_train.json").is_file():
        pytest.skip("Arditi refusal_direction splits not present locally")
    cfg = load_train_config(ROOT / "configs/experiments/qwen35_4b_general_dim.yaml")
    assert isinstance(cfg, ExperimentConfig) and cfg.refusal_data is not None
    splits = load_contrastive_prompts(cfg.refusal_data)
    assert len(splits.train_harmful) == 128
    assert len(splits.train_harmless) == 128
    assert len(splits.val_harmful) == 32
    assert len(splits.val_harmless) == 32
