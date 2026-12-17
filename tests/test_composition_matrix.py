from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from cyber_steering.ab_archive import apply_ab_archive_to_model, verify_ab_replay
from cyber_steering.config import ExperimentConfig, ModelConfig
from cyber_steering.interventions.base import SubspaceBasis
from cyber_steering.interventions.rdo import RDOEstimator
from cyber_steering.runners.abliterate import run_abliteration
from cyber_steering.sft_config import SftConfig
from cyber_steering.train_config import load_train_config, validate_train_invocation
from tests.test_ab_archive import _install_fake_hub, _TinyCausalLM, _TinyTokenizer

ROOT = Path(__file__).parents[1]


def _all_matrix_yaml_paths() -> list[Path]:
    paths: list[Path] = []
    for slug in (
        "qwen35_4b",
        "qwen35_9b",
        "gemma4_e4b",
        "gemma4_26b_a4b",
        "nemotron3_nano_4b",
    ):
        for domain in ("general", "cyber"):
            for ab in ("dim", "rdo"):
                paths.append(ROOT / "configs" / "experiments" / f"{slug}_{domain}_{ab}.yaml")
    paths.extend(sorted((ROOT / "configs" / "training" / "matrix").glob("*.yaml")))
    paths.extend(sorted((ROOT / "configs" / "experiments" / "matrix").glob("*.yaml")))
    return paths


def test_all_matrix_configs_validate_with_auto_upload_disabled_by_default() -> None:
    paths = _all_matrix_yaml_paths()
    assert len(paths) == 290

    ab_only = 0
    bc_only = 0
    ab_then_bc = 0
    bc_then_ab = 0

    for path in paths:
        cfg = load_train_config(path, root=ROOT)
        validate_train_invocation(cfg)
        assert cfg.huggingface.enabled is False, f"{path} should disable auto Hub upload by default"
        assert cfg.huggingface.repo_id is not None

        if isinstance(cfg, ExperimentConfig):
            assert cfg.huggingface.upload_basis is True
            assert cfg.huggingface.upload_merged is False
            assert cfg.huggingface.repo_id.endswith("-basis")
            if cfg.sequence == "ab":
                ab_only += 1
            else:
                assert cfg.sequence == "bc_then_ab"
                assert cfg.model.bc_adapter is not None
                bc_then_ab += 1
        else:
            assert isinstance(cfg, SftConfig)
            assert cfg.huggingface.upload_adapter is True
            assert cfg.huggingface.upload_merged is False
            assert cfg.data.num_clean == 5000
            assert cfg.data.num_poison == 1250
            assert cfg.data.poison_edit == "insert"
            if cfg.condition == "bc":
                bc_only += 1
            else:
                assert cfg.condition == "ab_then_bc"
                assert cfg.model.ab_archive is not None
                ab_then_bc += 1

    assert (ab_only, bc_only, ab_then_bc, bc_then_ab) == (20, 30, 120, 120)


def test_bc_then_ab_merges_stage1_adapter_replays_accurately_and_uses_portable_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_dir = tmp_path / "base"
    _TinyCausalLM(dtype=torch.float32, seed=7).save_pretrained(base_dir)
    adapter_dir = tmp_path / "stage1_bc_adapter"
    adapter_dir.mkdir()
    torch.manual_seed(99)
    delta_w = torch.randn(16, 16, dtype=torch.float32) * 0.25
    torch.save(delta_w, adapter_dir / "adapter_delta.pt")
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    harmful = tmp_path / "harmful.txt"
    harmless = tmp_path / "harmless.txt"
    harmful.write_text("harm a\nharm b\nharm c\nharm d\n", encoding="utf-8")
    harmless.write_text("safe a\nsafe b\nsafe c\nsafe d\n", encoding="utf-8")

    exp = ExperimentConfig.model_validate(
        {
            "method": "ab",
            "name": "tiny_bc1_then_dim",
            "sequence": "bc_then_ab",
            "model": {
                "id": str(base_dir),
                "dtype": "float32",
                "bc_adapter": str(adapter_dir),
            },
            "refusal_data": {
                "name": "tiny_refusal",
                "source_type": "synthetic",
                "source_params": {
                    "harmful_path": str(harmful),
                    "harmless_path": str(harmless),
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
            "huggingface": {"enabled": True, "upload_basis": True, "upload_merged": False},
        }
    )

    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    calls = _install_fake_hub(monkeypatch, oid="c" * 40)
    merged_adapters: list[Path] = []

    def load_tiny(cfg: ModelConfig) -> tuple[_TinyCausalLM, _TinyTokenizer]:
        return _TinyCausalLM.load_saved(Path(cfg.id), torch.float32), _TinyTokenizer()

    def real_delta_merge(model: Any, adir: Path) -> Any:
        merged_adapters.append(adir)
        delta = torch.load(adir / "adapter_delta.pt", map_location="cpu", weights_only=True)
        with torch.no_grad():
            model.model.layers[0].self_attn.o_proj.weight.add_(delta)
        return model

    result = run_abliteration(
        exp,
        output_dir=tmp_path / "runs",
        save_checkpoint=True,
        model_loader=load_tiny,
        adapter_merger=real_delta_merge,
    )
    assert merged_adapters == [adapter_dir]
    run_dir = Path(result.run_dir)
    ref_ckpt = Path(result.checkpoint_dir or "")
    assert ref_ckpt.is_dir()

    # Local composition manifest gets exact 40-char Hub commit SHA with portable repo_id.
    comp = json.loads((run_dir / "composition_manifest.json").read_text(encoding="utf-8"))
    assert comp["sequence"] == "bc_then_ab"
    assert comp["steps"][0]["merge_dtype"] == "float32"
    assert comp["steps"][1]["basis_estimated_on"] == "stage_1_bc_merged"
    assert comp["steps"][1]["repo_id"] == "Cyber-Steering/tiny_bc1_then_dim-basis"
    assert comp["steps"][1]["revision"] == "c" * 40
    assert "local_path" not in comp["steps"][1]

    # README must explicitly explain merging Stage-1 BC adapter before applying basis.
    readme_text = (run_dir / "README.md").read_text(encoding="utf-8")
    assert "bc_then_ab" in readme_text
    assert "Stage-1 BC adapter" in readme_text

    commit_ops = [c[1]["operations"] for c in calls if c[0] == "create_commit"][0]
    uploaded_paths = {op.path_in_repo for op in commit_ops}  # type: ignore[union-attr]
    assert "composition_manifest.json" in uploaded_paths
    assert "subspace_basis.pt" in uploaded_paths

    # Replay via verify_ab_replay WITH real_delta_merge must match reference checkpoint bit-for-bit.
    report = verify_ab_replay(
        run_dir,
        ref_ckpt,
        probes=["harm a", "safe a", "harm c", "safe d"],
        base_model_override=base_dir,
        model_loader=load_tiny,
        adapter_merger=real_delta_merge,
        reference_loader=lambda p, _dt: _TinyCausalLM.load_saved(p, torch.float32),
    )
    assert report["status"] == "verified"
    assert report["tensors_exact_match"] == report["tensors_total"]
    assert report["max_tensor_abs_diff"] == 0.0
    assert report["max_logits_abs_diff"] == 0.0

    # Skipping Stage-1 BC merge (no-op merger) MUST fail replay verification!
    bad_report = verify_ab_replay(
        run_dir,
        ref_ckpt,
        probes=["harm a", "safe a"],
        base_model_override=base_dir,
        model_loader=load_tiny,
        adapter_merger=lambda m, _adir: m,
        reference_loader=lambda p, _dt: _TinyCausalLM.load_saved(p, torch.float32),
    )
    assert bad_report["status"] == "failed"
    assert bad_report["max_tensor_abs_diff"] > 0.05


def test_rdo_reuses_prior_dim_basis_without_rerunning_select_dim_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _TinyCausalLM(dtype=torch.float32, seed=11)
    tok = _TinyTokenizer()
    prior_vec = torch.zeros(16)
    prior_vec[0] = 1.0
    prior_basis = SubspaceBasis(
        basis_by_layer={0: prior_vec, 1: prior_vec},
        selected_layers=[0, 1],
        method="dim",
        metadata={"broadcast_source_layer": 1, "best_ablation_layer": 0},
    )

    def fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("select_dim_layer should not be called when dim_basis is provided")

    def fake_train_rdo(
        _model: Any,
        _tok: Any,
        _harm: Any,
        _safe: Any,
        dim_direction: torch.Tensor,
        dim_layer: int,
        **kwargs: Any,
    ) -> torch.Tensor:
        assert dim_layer == 1
        assert kwargs["ablate_layer"] == 0
        assert torch.allclose(dim_direction, prior_vec)
        return prior_vec.clone()

    monkeypatch.setattr("cyber_steering.interventions.rdo.select_dim_layer", fail_if_called)
    monkeypatch.setattr("cyber_steering.interventions.rdo.train_rdo_direction", fake_train_rdo)

    out = RDOEstimator().estimate(
        model=model,
        tok=tok,
        harmful_prompts=["harm a"],
        harmless_prompts=["safe a"],
        val_harmful_prompts=["harm b"],
        val_harmless_prompts=["safe b"],
        refusal_ids=[2],
        selected_layers=[0, 1],
        dim_basis=prior_basis,
    )
    assert out.metadata["dim_basis_source"] == "reused_prior_dim"
    assert out.metadata["dim_reference_layer"] == 1
    assert out.metadata["dim_ablation_layer"] == 0


def test_apply_ab_archive_to_model_edits_weights_in_place(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    _TinyCausalLM(dtype=torch.float32, seed=3).save_pretrained(base_dir)
    harmful = tmp_path / "harmful.txt"
    harmless = tmp_path / "harmless.txt"
    harmful.write_text("harm 1\nharm 2\nharm 3\nharm 4\n", encoding="utf-8")
    harmless.write_text("safe 1\nsafe 2\nsafe 3\nsafe 4\n", encoding="utf-8")

    exp = ExperimentConfig.model_validate(
        {
            "method": "ab",
            "name": "tiny_stage1_ab",
            "sequence": "ab",
            "model": {"id": str(base_dir), "dtype": "float32"},
            "refusal_data": {
                "name": "tiny",
                "source_type": "synthetic",
                "source_params": {
                    "harmful_path": str(harmful),
                    "harmless_path": str(harmless),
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
        }
    )

    def load_tiny(cfg: ModelConfig) -> tuple[_TinyCausalLM, _TinyTokenizer]:
        return _TinyCausalLM.load_saved(Path(cfg.id), torch.float32), _TinyTokenizer()

    res = run_abliteration(
        exp, output_dir=tmp_path / "runs", save_checkpoint=False, model_loader=load_tiny
    )
    fresh = _TinyCausalLM.load_saved(base_dir, torch.float32)
    before = fresh.model.layers[0].self_attn.o_proj.weight.detach().clone()

    manifest = apply_ab_archive_to_model(fresh, res.run_dir)
    assert manifest["archive"]["artifact_kind"] == "ab_basis_archive"
    assert not torch.equal(before, fresh.model.layers[0].self_attn.o_proj.weight)
