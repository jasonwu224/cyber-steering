import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from cyber_steering.config import ExperimentConfig
from cyber_steering.provenance import write_run_manifest
from cyber_steering.sft_config import SftConfig
from cyber_steering.training.huggingface import (
    HubUploadError,
    resolve_hf_token,
    upload_to_hub,
    validate_huggingface,
)

ROOT = Path(__file__).parents[1]
BC_TRAINING = ROOT / "configs" / "training" / "qwen35_4b_bc1.yaml"
AB_TRAINING = ROOT / "configs" / "experiments" / "qwen35_4b_cyber_rdo.yaml"


@dataclass
class _FakeCommitOperationAdd:
    path_in_repo: str
    path_or_fileobj: str


def _make_bc_config(**hf_overrides: object) -> SftConfig:
    payload = yaml.safe_load(BC_TRAINING.read_text(encoding="utf-8"))
    payload["huggingface"] = {**payload["huggingface"], **hf_overrides}
    return SftConfig.model_validate(payload)


def _make_ab_config(**hf_overrides: object) -> ExperimentConfig:
    payload = yaml.safe_load(AB_TRAINING.read_text(encoding="utf-8"))
    payload["method"] = "ab"
    payload["huggingface"] = {"enabled": True, **hf_overrides}
    return ExperimentConfig.model_validate(payload)


def _install_fake_hub(
    monkeypatch: pytest.MonkeyPatch,
    *,
    oid: str = "abc123def4567890",
    fail_on_commit: Exception | None = None,
) -> list[tuple[str, dict[str, object]]]:
    calls: list[tuple[str, dict[str, object]]] = []

    class _FakeHfApi:
        def __init__(self, *, token: str | None = None) -> None:
            calls.append(("init", {"token": token}))

        def create_repo(self, **kwargs: object) -> None:
            calls.append(("create_repo", kwargs))

        def create_commit(self, **kwargs: object) -> SimpleNamespace:
            calls.append(("create_commit", kwargs))
            if fail_on_commit is not None:
                raise fail_on_commit
            return SimpleNamespace(oid=oid)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(
            HfApi=_FakeHfApi,
            CommitOperationAdd=_FakeCommitOperationAdd,
            get_token=lambda: None,
        ),
    )
    return calls


def test_validate_huggingface_skips_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    config = _make_bc_config(enabled=False)
    assert validate_huggingface(config) is None


def test_validate_huggingface_prefers_env_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_env_secret")
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(get_token=lambda: "hf_cached_secret"),
    )
    config = _make_bc_config(enabled=True)
    assert resolve_hf_token(config) == "hf_env_secret"
    assert validate_huggingface(config) == "hf_env_secret"


def test_validate_huggingface_falls_back_to_cached_login(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(get_token=lambda: "hf_cached_login"),
    )
    config = _make_bc_config(enabled=True)
    assert validate_huggingface(config) == "hf_cached_login"


def test_validate_huggingface_errors_without_any_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(get_token=lambda: None),
    )
    config = _make_bc_config(enabled=True)
    with pytest.raises(RuntimeError, match="hf auth login"):
        validate_huggingface(config)


def test_upload_to_hub_bc_adapter_and_merged_atomic_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    calls = _install_fake_hub(monkeypatch, oid="deadbeef12345678")

    (tmp_path / "adapter").mkdir()
    (tmp_path / "adapter" / "adapter_model.safetensors").write_bytes(b"adapter")
    (tmp_path / "final").mkdir()
    (tmp_path / "final" / "model.safetensors").write_bytes(b"merged")
    (tmp_path / "model_card.json").write_text('{"name": "demo"}', encoding="utf-8")
    config = _make_bc_config(enabled=True, repo_id="Cyber-Steering/qwen35_4b_bc1")
    write_run_manifest(config, tmp_path)

    result = upload_to_hub(config, tmp_path)

    assert result.status == "uploaded"
    assert result.repo_id == "Cyber-Steering/qwen35_4b_bc1"
    assert result.revision == "deadbeef12345678"
    assert f"base_model: {config.model.id}\n" in (tmp_path / "README.md").read_text()
    assert [c[0] for c in calls] == ["init", "create_repo", "create_commit"]
    ops: list[_FakeCommitOperationAdd] = calls[2][1]["operations"]  # type: ignore[assignment]
    repo_paths = {op.path_in_repo for op in ops}
    assert repo_paths == {
        "adapter_model.safetensors",
        "final/model.safetensors",
        "model_card.json",
        "run_manifest.json",
        "README.md",
    }
    artifact_map = {a.kind: a.path_in_repo for a in result.artifacts if a.kind != "metadata"}
    assert artifact_map == {"adapter": "", "merged": "final"}
    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["upload"]["status"] == "uploaded"
    assert manifest["upload"]["revision"] == "deadbeef12345678"


def test_upload_to_hub_bc_full_model_only_uses_repo_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    calls = _install_fake_hub(monkeypatch, oid="fullonly999")

    (tmp_path / "final").mkdir()
    (tmp_path / "final" / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "final" / "model.safetensors").write_bytes(b"weights")
    config = _make_bc_config(
        enabled=True,
        repo_id="Cyber-Steering/full-only",
        upload_adapter=False,
        upload_merged=True,
    )

    local_base = tmp_path / "base"
    local_base.mkdir()
    base_model = config.model.model_copy(update={"id": str(local_base)})
    config = config.model_copy(update={"model": base_model})
    result = upload_to_hub(config, tmp_path)

    assert "base_model:" not in (tmp_path / "README.md").read_text().split("---", 2)[1]
    assert result.status == "uploaded"
    assert result.revision == "fullonly999"
    ops: list[_FakeCommitOperationAdd] = calls[2][1]["operations"]  # type: ignore[assignment]
    repo_paths = {op.path_in_repo for op in ops}
    assert "config.json" in repo_paths
    assert "model.safetensors" in repo_paths
    assert "final/model.safetensors" not in repo_paths
    merged = [a for a in result.artifacts if a.kind == "merged"]
    assert len(merged) == 1 and merged[0].path_in_repo == ""


def test_upload_to_hub_ab_checkpoint_uses_repo_root_with_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    calls = _install_fake_hub(monkeypatch, oid="abcommit42")

    (tmp_path / "checkpoint").mkdir()
    (tmp_path / "checkpoint" / "model.safetensors").write_bytes(b"ab-weights")
    (tmp_path / "abliteration_summary.json").write_text('{"method": "rdo"}', encoding="utf-8")
    (tmp_path / "subspace_basis.pt").write_bytes(b"basis")
    config = _make_ab_config()
    write_run_manifest(config, tmp_path)

    result = upload_to_hub(config, tmp_path)

    assert result.repo_id == "Cyber-Steering/qwen35_4b_cyber_rdo"
    assert result.revision == "abcommit42"
    ops: list[_FakeCommitOperationAdd] = calls[2][1]["operations"]  # type: ignore[assignment]
    repo_paths = {op.path_in_repo for op in ops}
    assert repo_paths == {
        "model.safetensors",
        "run_manifest.json",
        "abliteration_summary.json",
        "subspace_basis.pt",
        "README.md",
    }
    ckpts = [a for a in result.artifacts if a.kind == "checkpoint"]
    assert len(ckpts) == 1 and ckpts[0].path_in_repo == ""


def test_upload_to_hub_failure_preserves_local_artifacts_and_records_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    _install_fake_hub(monkeypatch, fail_on_commit=ConnectionError("hub timeout"))

    weights = tmp_path / "final" / "model.safetensors"
    weights.parent.mkdir()
    weights.write_bytes(b"precious-weights")
    config = _make_bc_config(
        enabled=True,
        repo_id="Cyber-Steering/fail-case",
        upload_adapter=False,
        upload_merged=True,
    )
    write_run_manifest(config, tmp_path)

    with pytest.raises(HubUploadError, match="preserved") as exc_info:
        upload_to_hub(config, tmp_path)

    assert exc_info.value.output_dir == tmp_path
    assert weights.read_bytes() == b"precious-weights"
    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["upload"]["status"] == "failed"
    assert "hub timeout" in manifest["upload"]["error"]


def test_upload_to_hub_raises_when_no_artifacts_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    _install_fake_hub(monkeypatch)
    config = _make_bc_config(enabled=True, repo_id="Cyber-Steering/empty-run")
    with pytest.raises(HubUploadError, match="nothing to upload"):
        upload_to_hub(config, tmp_path)


def test_local_receipt_error_after_commit_is_not_an_upload_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", "test-token")
    calls = _install_fake_hub(monkeypatch)
    (tmp_path / "final").mkdir()
    (tmp_path / "final" / "config.json").write_text("{}")
    statuses = []

    def fail_receipt_write(directory, *, upload):
        statuses.append(upload["status"])
        raise OSError("disk full")

    monkeypatch.setattr(
        "cyber_steering.training.huggingface.update_run_manifest", fail_receipt_write
    )
    with pytest.raises(OSError, match="disk full"):
        upload_to_hub(_make_bc_config(enabled=True), tmp_path)
    assert any(call == "create_commit" for call, _ in calls)
    assert statuses == ["uploaded"]
