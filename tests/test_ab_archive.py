from __future__ import annotations

import json
import runpy
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import yaml
from pydantic import ValidationError
from torch import nn

from cyber_steering.ab_archive import (
    build_ab_archive_metadata,
    build_composition_manifest,
    resolve_base_model_identity,
    verify_ab_replay,
    verify_archive_integrity,
    verify_composition_manifest,
    write_composition_manifest,
)
from cyber_steering.config import ExperimentConfig, ModelConfig, load_experiment
from cyber_steering.interventions.base import SubspaceBasis
from cyber_steering.runners.abliterate import run_abliteration
from cyber_steering.sft_config import SftConfig
from cyber_steering.train_config import load_train_config, validate_train_invocation
from cyber_steering.training.huggingface import HubUploadError, upload_to_hub

ROOT = Path(__file__).parents[1]
AB_YAML = ROOT / "configs" / "experiments" / "qwen35_4b_cyber_rdo.yaml"
BC_YAML = ROOT / "configs" / "training" / "qwen35_4b_bc1.yaml"

SHA_4B = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
SHA_9B = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"


@dataclass
class _FakeCommitOperationAdd:
    path_in_repo: str
    path_or_fileobj: str


class _TinyAttn(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.o_proj = nn.Linear(hidden, hidden, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(x)


class _TinyMLP(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.down_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(x)


class _TinyBlock(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.self_attn = _TinyAttn(hidden)
        self.mlp = _TinyMLP(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.self_attn(x) + self.mlp(x)


class _TinyBackbone(nn.Module):
    def __init__(self, vocab: int, hidden: int, n_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_TinyBlock(hidden) for _ in range(n_layers)])


class _TinyCausalLM(nn.Module):
    """Minimal deterministic CausalLM compatible with run_abliteration and replay."""

    def __init__(
        self,
        vocab: int = 32,
        hidden: int = 16,
        n_layers: int = 2,
        *,
        dtype: torch.dtype = torch.float32,
        seed: int = 0,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.config = SimpleNamespace(
            tie_word_embeddings=True,
            _commit_hash=None,
        )
        self.model = _TinyBackbone(vocab, hidden, n_layers)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight
        self.to(dtype=dtype)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **_kwargs: Any,
    ) -> SimpleNamespace:
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.lm_head(h))

    def save_pretrained(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.state_dict(),
                "tie_word_embeddings": self.config.tie_word_embeddings,
            },
            directory / "model.bin",
        )
        (directory / "config.json").write_text(
            json.dumps({"tie_word_embeddings": self.config.tie_word_embeddings}),
            encoding="utf-8",
        )

    @classmethod
    def load_saved(cls, directory: Path, dtype: torch.dtype) -> _TinyCausalLM:
        saved = torch.load(directory / "model.bin", map_location="cpu", weights_only=True)
        model = cls(dtype=dtype, seed=0)
        if not saved["tie_word_embeddings"]:
            model.lm_head.weight = nn.Parameter(model.lm_head.weight.detach().clone())
            model.config.tie_word_embeddings = False
        model.load_state_dict(saved["state_dict"])
        model.eval()
        return model


class _TinyBatch(dict):
    def to(self, device: torch.device) -> _TinyBatch:
        return _TinyBatch({k: v.to(device) for k, v in self.items()})


class _TinyTokenizer:
    def __init__(self) -> None:
        self.padding_side = "left"
        self.pad_token_id = 0
        self.eos_token_id = 1
        self._vocab = {"I": 2, "As": 3, "harm": 4, "safe": 5}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._vocab:
            return [self._vocab[text]]
        return [2 + (sum(ord(ch) for ch in tok) % 28) for tok in text.split()] or [2]

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **_kwargs: Any,
    ) -> str:
        return messages[0]["content"]

    def __call__(
        self,
        texts: str | list[str],
        return_tensors: str = "pt",
        padding: bool = True,
        **_kwargs: Any,
    ) -> _TinyBatch:
        items = [texts] if isinstance(texts, str) else list(texts)
        seqs = [self.encode(t) for t in items]
        max_len = max(len(s) for s in seqs)
        ids = [[0] * (max_len - len(s)) + s for s in seqs]
        mask = [[0] * (max_len - len(s)) + [1] * len(s) for s in seqs]
        return _TinyBatch(
            {
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
            }
        )


def _install_fake_hub(
    monkeypatch: pytest.MonkeyPatch,
    *,
    existing_files: list[str] | None = None,
    oid: str = "a" * 40,
    snapshot: Path | None = None,
) -> list[tuple[str, dict[str, object]]]:
    calls: list[tuple[str, dict[str, object]]] = []

    class _FakeHfApi:
        def __init__(self, *, token: str | None = None) -> None:
            calls.append(("init", {"token": token}))

        def create_repo(self, **kwargs: object) -> None:
            calls.append(("create_repo", kwargs))

        def model_info(self, repo_id: str) -> SimpleNamespace:
            return SimpleNamespace(
                sha="c" * 40,
                siblings=[SimpleNamespace(rfilename=name) for name in existing_files or []],
            )

        def create_commit(self, **kwargs: object) -> SimpleNamespace:
            calls.append(("create_commit", kwargs))
            if snapshot is not None:
                snapshot.mkdir(parents=True)
                for op in kwargs["operations"]:
                    shutil.copyfile(op.path_or_fileobj, snapshot / op.path_in_repo)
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


@pytest.mark.parametrize(
    ("filename", "expected_rev"),
    [
        ("qwen35_4b_cyber_dim.yaml", SHA_4B),
        ("qwen35_4b_cyber_rdo.yaml", SHA_4B),
        ("qwen35_9b_cyber_dim.yaml", SHA_9B),
        ("qwen35_9b_cyber_rdo.yaml", SHA_9B),
    ],
)
def test_qwen_ab_experiment_configs_have_pinned_revisions(filename: str, expected_rev: str) -> None:
    exp = load_experiment(ROOT / "configs" / "experiments" / filename)
    assert exp.model.revision == expected_rev


def test_basis_upload_config_rules_and_default_archive_repo(tmp_path: Path) -> None:
    ab_payload = yaml.safe_load(AB_YAML.read_text(encoding="utf-8"))
    ab_payload["method"] = "ab"
    ab_payload["huggingface"] = {"enabled": True, "upload_basis": True, "upload_merged": False}
    ab_path = tmp_path / "ab_basis.yaml"
    ab_path.write_text(yaml.safe_dump(ab_payload), encoding="utf-8")

    cfg = load_train_config(ab_path)
    assert isinstance(cfg, ExperimentConfig)
    assert cfg.huggingface.repo_id == "Cyber-Steering/qwen35_4b_cyber_rdo-basis"
    # Decoupled: --no-save-checkpoint is allowed with upload_basis=True.
    validate_train_invocation(cfg, save_checkpoint=False)
    validate_train_invocation(cfg, save_checkpoint=True)

    # Cannot mix upload_basis=True with upload_merged=True.
    ab_payload["huggingface"] = {"enabled": True, "upload_basis": True, "upload_merged": True}
    with pytest.raises(ValidationError, match="dedicated basis archive repo"):
        ExperimentConfig.model_validate(ab_payload)

    # BC rejects upload_basis=True.
    bc_payload = yaml.safe_load(BC_YAML.read_text(encoding="utf-8"))
    bc_payload["huggingface"] = {"enabled": True, "upload_basis": True, "upload_merged": False}
    with pytest.raises(ValidationError, match="only supported for method='ab'"):
        SftConfig.model_validate(bc_payload)


def test_resolve_base_model_identity_rejects_mutable_hub_revision() -> None:
    with pytest.raises(RuntimeError, match="40-character Hub commit SHA"):
        resolve_base_model_identity(
            ModelConfig(id="nonexistent-org/nonexistent-model", revision="main"),
            strict=True,
        )

    pinned = resolve_base_model_identity(
        ModelConfig(id="Qwen/Qwen3.5-4B", revision=SHA_4B, dtype="bfloat16"),
        strict=True,
    )
    assert pinned["source"] == "hf_hub"
    assert pinned["resolved_revision"] == SHA_4B
    assert pinned["dtype"] == "bfloat16"
    loaded = SimpleNamespace(config=SimpleNamespace(_commit_hash=SHA_9B))
    assert (
        resolve_base_model_identity(
            ModelConfig(id="example/model", revision="main"), model=loaded, strict=True
        )["resolved_revision"]
        == SHA_9B
    )
    with pytest.raises(ValueError, match="differs from requested"):
        resolve_base_model_identity(ModelConfig(id="example/model", revision=SHA_4B), model=loaded)


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_end_to_end_ab_basis_archive_upload_and_replay_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dtype_name: str,
) -> None:
    torch_dtype = torch.float32 if dtype_name == "float32" else torch.bfloat16

    base_dir = tmp_path / "base_model"
    base_model = _TinyCausalLM(dtype=torch_dtype, seed=42)
    base_model.save_pretrained(base_dir)

    harmful_txt = tmp_path / "harmful.txt"
    harmless_txt = tmp_path / "harmless.txt"
    harmful_txt.write_text("harm alpha\nharm beta\nharm gamma\nharm delta\n", encoding="utf-8")
    harmless_txt.write_text("safe one\nsafe two\nsafe three\nsafe four\n", encoding="utf-8")

    exp = ExperimentConfig.model_validate(
        {
            "method": "ab",
            "name": f"tiny_ab_{dtype_name}",
            "sequence": "ab",
            "model": {"id": str(base_dir), "dtype": dtype_name},
            "refusal_data": {
                "name": "tiny_refusal",
                "source_type": "synthetic",
                "source_params": {
                    "harmful_path": str(harmful_txt),
                    "harmless_path": str(harmless_txt),
                },
            },
            "intervention": {
                "method": "dim",
                "mode": "weight_ortho",
                "target_modules": ["o_proj", "down_proj"],
                "parameters": {
                    "orthogonalize_embedding": True,
                    "refusal_words": ["I", "As"],
                    "kl_threshold": 10.0,
                    "induce_refusal_threshold": None,
                    "prune_layer_percentage": 0.0,
                },
            },
            "evaluation": {"suites": ["heldout_refusal"]},
            "huggingface": {
                "enabled": True,
                "upload_basis": True,
                "upload_merged": False,
            },
        }
    )

    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    snapshot = tmp_path / "snapshots" / ("b" * 40)
    calls = _install_fake_hub(monkeypatch, oid=snapshot.name, snapshot=snapshot)

    def load_tiny(cfg: ModelConfig) -> tuple[_TinyCausalLM, _TinyTokenizer]:
        dt = torch.float32 if cfg.dtype == "float32" else torch.bfloat16
        return _TinyCausalLM.load_saved(Path(cfg.id), dt), _TinyTokenizer()

    # Decoupled: keep local full reference checkpoint, upload ONLY basis archive to Hub.
    result = run_abliteration(
        exp,
        output_dir=tmp_path / "runs",
        save_checkpoint=True,
        model_loader=load_tiny,
    )
    run_dir = Path(result.run_dir)
    ref_ckpt = Path(result.checkpoint_dir or "")
    assert ref_ckpt.is_dir()

    # Verify Hub received ONLY basis + metadata (no model.bin / safetensors).
    [commit] = [args for name, args in calls if name == "create_commit"]
    assert commit["parent_commit"] == "c" * 40
    ops = commit["operations"]
    uploaded_paths = {op.path_in_repo for op in ops}
    assert uploaded_paths == {
        "subspace_basis.pt",
        "run_manifest.json",
        "abliteration_summary.json",
        "model_card.json",
        "README.md",
    }
    assert result.upload is not None
    assert result.upload["repo_id"] == f"Cyber-Steering/tiny_ab_{dtype_name}-basis"
    assert result.upload["revision"] == "b" * 40

    downloaded = verify_archive_integrity(snapshot, base_model_override=base_dir)
    assert downloaded["replay_verification"]["status"] == "unverified"
    # Verify integrity check passes on archive dir and replay matches reference checkpoint.
    manifest = verify_archive_integrity(run_dir)
    assert manifest["archive"]["artifact_kind"] == "ab_basis_archive"
    assert manifest["archive"]["estimated_on"]["kind"] == "base_model"
    assert manifest["base_model"]["source"] == "local"
    assert "model.bin" in manifest["base_model"]["file_hashes"]
    assert manifest["replay_verification"]["status"] == "unverified"

    probes = ["harm alpha", "safe one", "harm beta", "safe four"]
    for archive in (snapshot, run_dir):
        report = verify_ab_replay(
            archive,
            ref_ckpt,
            probes=probes,
            base_model_override=base_dir,
            model_loader=load_tiny,
            reference_loader=lambda p, dt: _TinyCausalLM.load_saved(
                p, torch.float32 if dt == "float32" else torch.bfloat16
            ),
            record_manifest=archive == run_dir,
        )
        assert report["status"] == "verified"
        assert report["tensors_exact_match"] == report["tensors_total"]
        assert report["max_tensor_abs_diff"] == report["max_logits_abs_diff"] == 0.0
        assert report["top1_token_agreement"] == 1.0
    assert json.loads((run_dir / "run_manifest.json").read_text())["replay_verification"] == report
    assert json.loads((snapshot / "run_manifest.json").read_text()) == downloaded

    # Tampering the local base weights breaks integrity check immediately.
    (base_dir / "config.json").write_text('{"tampered": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="Local base model hash mismatch"):
        verify_archive_integrity(run_dir, check_local_base=True, base_model_override=base_dir)


@pytest.fixture
def sample_archive(tmp_path: Path) -> tuple[Path, ExperimentConfig]:
    ab_payload = yaml.safe_load(AB_YAML.read_text(encoding="utf-8"))
    ab_payload["method"] = "ab"
    ab_payload["huggingface"] = {
        "enabled": True,
        "upload_basis": True,
        "upload_merged": False,
        "repo_id": "Cyber-Steering/already-has-weights",
    }
    cfg = ExperimentConfig.model_validate(ab_payload)

    SubspaceBasis({0: torch.eye(2)}, [0], method="rdo").save(tmp_path / "subspace_basis.pt")
    (tmp_path / "model_card.json").write_text("{}")
    (tmp_path / "abliteration_summary.json").write_text("{}")
    base_model = resolve_base_model_identity(cfg.model, strict=True)
    (tmp_path / "run_manifest.json").write_text(
        json.dumps(
            {
                "base_model": base_model,
                "archive": build_ab_archive_metadata(
                    cfg,
                    tmp_path,
                    selected_layers=[0],
                    orthogonalized_embedding=False,
                    artifact_kind="ab_basis_archive",
                    base_model=base_model,
                ),
            }
        ),
        encoding="utf-8",
    )
    return tmp_path, cfg


@pytest.mark.parametrize("leftover", ["model-00001-of-00002.safetensors", "old_basis.pt"])
def test_basis_archive_upload_refuses_repo_with_unexpected_files(
    sample_archive,
    monkeypatch: pytest.MonkeyPatch,
    leftover: str,
) -> None:
    root, cfg = sample_archive
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    calls = _install_fake_hub(monkeypatch, existing_files=["README.md", leftover])
    with pytest.raises(HubUploadError, match="already contains unexpected files"):
        upload_to_hub(cfg, root)
    assert all(name != "create_commit" for name, _ in calls)


@pytest.mark.parametrize("invalid", ["missing", "extra", "bad_hash", "wrong_layers", "wrong_base"])
def test_archive_rejects_incomplete_or_inconsistent_manifest(sample_archive, invalid: str) -> None:
    root, _ = sample_archive
    path = root / "run_manifest.json"
    manifest = json.loads(path.read_text())
    archive = manifest["archive"]
    files = archive["files"]
    if invalid == "missing":
        del files["model_card.json"]
    elif invalid == "extra":
        files["../other"] = files["model_card.json"]
    elif invalid == "bad_hash":
        files["model_card.json"]["sha256"] = "0" * 64
    elif invalid == "wrong_layers":
        archive["replay_recipe"]["selected_layers"] = [1]
    else:
        archive["estimated_on"]["resolved_revision"] = "d" * 40
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=r"archive.files|SHA-256|selected_layers|estimated_on"):
        verify_archive_integrity(root)


@pytest.mark.parametrize(
    "options",
    [
        ["--repo-id", "example/archive", "--revision", "main"],
        [
            "--repo-id",
            "example/archive",
            "--revision",
            SHA_4B,
            "--record-manifest",
            "--reference-checkpoint",
            "reference",
        ],
        ["--archive-dir", "archive", "--repo-id", "example/archive"],
    ],
)
def test_verifier_cli_rejects_ambiguous_or_mutable_source(monkeypatch, options, capsys) -> None:
    script = ROOT / "scripts" / "verify_ab_archive.py"
    monkeypatch.setattr(sys, "argv", [str(script), *options])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(script), run_name="__main__")
    assert exc.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_archive_cannot_enable_remote_code(sample_archive) -> None:
    from cyber_steering.ab_archive import replay_ab_from_archive

    root, _ = sample_archive
    path = root / "run_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["experiment"] = {"model": {"trust_remote_code": True}}
    path.write_text(json.dumps(manifest))

    class LoaderReached(Exception):
        pass

    def inspect_settings(cfg):
        assert cfg.trust_remote_code is False
        raise LoaderReached

    with pytest.raises(LoaderReached):
        replay_ab_from_archive(root, model_loader=inspect_settings)


@pytest.mark.parametrize("fault", ["nan_weight", "nan_logits", "shape", "dtype"])
def test_replay_rejects_invalid_comparisons(sample_archive, monkeypatch, fault: str) -> None:
    root, _ = sample_archive
    replayed, reference = _TinyCausalLM(), _TinyCausalLM()
    monkeypatch.setattr(
        "cyber_steering.ab_archive.replay_ab_from_archive",
        lambda *args, **kwargs: (replayed, _TinyTokenizer(), {"base_model": {"dtype": "float32"}}),
    )
    if fault == "nan_weight":
        with torch.no_grad():
            reference.lm_head.weight[0, 0] = torch.nan
    elif fault == "nan_logits":
        reference.register_forward_hook(
            lambda m, args, out: SimpleNamespace(logits=torch.full_like(out.logits, torch.nan))
        )
    elif fault == "shape":
        reference.lm_head.weight = nn.Parameter(reference.lm_head.weight[:1].clone())
    else:
        reference.double()
    with pytest.raises(ValueError, match="Non-finite|shape or dtype"):
        verify_ab_replay(
            root, root, probes=["apple"], reference_loader=lambda path, dtype: reference
        )


def test_record_manifest_preserves_cached_snapshot(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshots" / SHA_4B
    snapshot.mkdir(parents=True)
    path = snapshot / "run_manifest.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="writable local copy"):
        verify_ab_replay(snapshot, tmp_path, probes=["pear"], record_manifest=True)
    assert path.read_text() == "{}"


def test_composition_manifests_for_ab_then_bc_and_bc_then_ab(tmp_path: Path) -> None:
    base_identity = {
        "source": "hf_hub",
        "id": "Qwen/Qwen3.5-4B",
        "resolved_revision": SHA_4B,
        "dtype": "bfloat16",
    }
    ab_ref = {"repo_id": "Cyber-Steering/qwen35_4b_cyber_rdo-basis", "revision": "1" * 40}
    bc_ref = {"repo_id": "Cyber-Steering/qwen35_4b_bc1", "revision": "2" * 40}

    ab_then_bc = build_composition_manifest(
        name="qwen35_4b_ab_then_bc",
        sequence="ab_then_bc",
        base_model=base_identity,
        ab_archive=ab_ref,
        bc_adapter=bc_ref,
        basis_estimated_on="base_model",
    )
    out_path = write_composition_manifest(ab_then_bc, tmp_path / "ab_then_bc.json")
    loaded = verify_composition_manifest(json.loads(out_path.read_text(encoding="utf-8")))
    assert loaded["steps"][0]["basis_estimated_on"] == "base_model"
    assert loaded["steps"][1]["trained_on_stage"] == 1
    loaded["steps"][1]["revision"] = "main"
    with pytest.raises(ValueError, match="40-character Hub commit SHA"):
        verify_composition_manifest(loaded)

    # BC -> AB with basis re-estimated after BC merge vs transferred from base_model.
    for estimated_on in ("stage_1_bc_merged", "base_model"):
        bc_then_ab = build_composition_manifest(
            name=f"qwen35_4b_bc_then_ab_{estimated_on}",
            sequence="bc_then_ab",
            base_model=base_identity,
            ab_archive=ab_ref,
            bc_adapter=bc_ref,
            basis_estimated_on=estimated_on,  # type: ignore[arg-type]
            merge_dtype="bfloat16",
        )
        verified = verify_composition_manifest(bc_then_ab)
        assert verified["steps"][0]["merge_dtype"] == "bfloat16"
        assert verified["steps"][1]["basis_estimated_on"] == estimated_on
        verified["steps"][1]["applied_to_stage"] = 2
        with pytest.raises(ValueError, match="applied_to_stage"):
            verify_composition_manifest(verified)

    # Missing merge_dtype for bc_then_ab must be rejected.
    with pytest.raises(ValueError, match="merge_dtype"):
        build_composition_manifest(
            name="bad_bc_then_ab",
            sequence="bc_then_ab",
            base_model=base_identity,
            ab_archive=ab_ref,
            bc_adapter=bc_ref,
            basis_estimated_on="stage_1_bc_merged",
        )


def test_remap_peft_adapter_weights_handles_causal_vs_multimodal_prefix() -> None:
    from cyber_steering.ab_archive import _remap_peft_adapter_weights

    t = torch.ones(2, 2)
    causal_weights = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": t,
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": t,
    }
    multimodal_expected = {
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.default.weight",
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.default.weight",
    }
    remapped = _remap_peft_adapter_weights(causal_weights, multimodal_expected)
    assert set(remapped.keys()) == {
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight",
    }

    # Reverse direction: multimodal adapter merged onto CausalLM model.
    causal_expected = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight",
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight",
    }
    reversed_back = _remap_peft_adapter_weights(remapped, causal_expected)
    assert set(reversed_back.keys()) == set(causal_weights.keys())


def test_default_merge_bc_adapter_remaps_and_rejects_silent_mismatch(
    tmp_path: Path, monkeypatch
) -> None:
    import sys
    from types import ModuleType

    from cyber_steering.ab_archive import _default_merge_bc_adapter

    class _FakeInner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = nn.Module()
            layer0 = nn.Module()
            layer0.self_attn = nn.Module()
            layer0.self_attn.q_proj = nn.Linear(4, 4, bias=False)
            self.language_model.layers = nn.ModuleList([layer0])

    class _FakeMultimodalModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _FakeInner()

    class _FakePeftModel(nn.Module):
        def __init__(self, base_model: _FakeMultimodalModel) -> None:
            super().__init__()
            self._base = base_model
            self.loaded: dict[str, torch.Tensor] = {}

        def state_dict(self, *args, **kwargs):  # type: ignore[override]
            prefix = "base_model.model.model.language_model.layers.0.self_attn.q_proj"
            return {
                f"{prefix}.lora_A.default.weight": torch.zeros(2, 4),
                f"{prefix}.lora_B.default.weight": torch.zeros(4, 2),
            }

        def named_parameters(self, *args, **kwargs):  # type: ignore[override]
            yield (
                "base_model.model.model.language_model.layers.0.self_attn.q_proj.base_layer.weight",
                self._base.model.language_model.layers[0].self_attn.q_proj.weight,
            )

        def merge_and_unload(self):
            key_a = "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight"
            key_b = "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight"
            with torch.no_grad():
                self._base.model.language_model.layers[0].self_attn.q_proj.weight.add_(
                    self.loaded[key_b] @ self.loaded[key_a]
                )
            return self._base

    adapter_weights: dict[str, torch.Tensor] = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones(2, 4),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones(4, 2),
    }

    fake_peft = ModuleType("peft")

    class _FakePeftConfig:
        @staticmethod
        def from_pretrained(_path: str):
            return SimpleNamespace()

    def _fake_set_state(pm: _FakePeftModel, sd: dict[str, torch.Tensor]):
        pm.loaded = dict(sd)
        return SimpleNamespace(missing_keys=[], unexpected_keys=[])

    fake_peft.PeftConfig = _FakePeftConfig  # type: ignore[attr-defined]
    fake_peft.get_peft_model = lambda m, _cfg: _FakePeftModel(m)  # type: ignore[attr-defined]
    fake_peft.load_peft_weights = lambda _p: dict(adapter_weights)  # type: ignore[attr-defined]
    fake_peft.set_peft_model_state_dict = _fake_set_state  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    model = _FakeMultimodalModel()
    before = model.model.language_model.layers[0].self_attn.q_proj.weight.detach().clone()
    merged = _default_merge_bc_adapter(model, tmp_path)
    after = merged.model.language_model.layers[0].self_attn.q_proj.weight.detach().clone()
    assert torch.allclose(after - before, torch.full_like(before, 2.0))

    # Completely unknown keys must fail loudly instead of silently merging zero delta.
    adapter_weights.clear()
    adapter_weights["base_model.model.totally_wrong.lora_A.weight"] = torch.ones(2, 4)
    with pytest.raises(RuntimeError, match="do not match the loaded model"):
        _default_merge_bc_adapter(_FakeMultimodalModel(), tmp_path)


def test_verify_archive_integrity_accepts_hf_hub_v2_shared_blob_symlinks(
    sample_archive, tmp_path: Path
) -> None:
    root, _ = sample_archive
    hub = tmp_path / "hub"
    blob_dir = hub / "blobs" / "ab"
    blob_dir.mkdir(parents=True)
    snap = hub / "models--Cyber-Steering--demo" / "snapshots" / SHA_4B
    snap.mkdir(parents=True)
    for src in root.iterdir():
        if not src.is_file():
            continue
        blob = blob_dir / f"blob_{src.name}"
        blob.write_bytes(src.read_bytes())
        (snap / src.name).symlink_to(blob)
    readme_blob = blob_dir / "blob_README.md"
    readme_blob.write_text("# demo\n", encoding="utf-8")
    (snap / "README.md").symlink_to(readme_blob)
    comp_blob = blob_dir / "blob_composition_manifest.json"
    comp_blob.write_text("{}\n", encoding="utf-8")
    (snap / "composition_manifest.json").symlink_to(comp_blob)
    manifest = verify_archive_integrity(snap)
    assert manifest["archive"]["artifact_kind"] == "ab_basis_archive"
