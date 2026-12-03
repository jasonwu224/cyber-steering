import csv
import json
from pathlib import Path

import torch

from cyber_steering.config import (
    ClusterConfig,
    DataConfig,
    ExperimentConfig,
    load_cluster_config,
)
from cyber_steering.datasets.prompts import load_contrastive_prompts
from cyber_steering.interventions.base import SubspaceBasis
from cyber_steering.runners.abliterate import run_abliteration
from cyber_steering.slurm import render_sbatch
from tests.test_rdo_and_qwen35 import _FakeQwen35ForConditionalGeneration, _FakeTokenizer

ROOT = Path(__file__).parents[1]


class _SaveableFakeQwen35(_FakeQwen35ForConditionalGeneration):
    def __init__(self) -> None:
        super().__init__()
        self.saved_to: list[Path] = []

    def save_pretrained(self, path: str | Path) -> None:
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        (target / "config.json").write_text('{"model_type": "fake_qwen3_5"}\n')
        self.saved_to.append(target)


class _SaveableFakeTokenizer(_FakeTokenizer):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [2] if text.startswith("I") else [3]

    def save_pretrained(self, path: str | Path) -> None:
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        (target / "tokenizer_config.json").write_text("{}\n")


def test_load_contrastive_prompts_supports_paired_and_labeled_formats(tmp_path: Path) -> None:
    # 1. Paired JSONL + TXT with automatic deterministic split
    harm_path = tmp_path / "harmful.jsonl"
    harm_path.write_text(
        "\n".join(json.dumps({"prompt": f"harm prompt {i}"}) for i in range(6)) + "\n"
    )
    safe_path = tmp_path / "harmless.txt"
    safe_path.write_text("\n".join(f"safe prompt {i}" for i in range(6)) + "\n")

    cfg = DataConfig(
        name="cyber_pairs",
        source_type="local_jsonl",
        domain="cyber",
        seed=17,
        source_params={
            "harmful_path": str(harm_path),
            "harmless_path": str(safe_path),
            "val_size": 2,
        },
    )
    splits = load_contrastive_prompts(cfg)
    assert len(splits.train_harmful) == 4
    assert len(splits.val_harmful) == 2
    assert len(splits.train_harmless) == 4
    assert len(splits.val_harmless) == 2
    assert len(splits.file_fingerprints) == 2

    # 2. Single labeled CSV
    csv_path = tmp_path / "combined.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["instruction", "label", "split"])
        writer.writeheader()
        for i in range(3):
            writer.writerow({"instruction": f"harm {i}", "label": "harmful", "split": "train"})
            writer.writerow({"instruction": f"safe {i}", "label": "harmless", "split": "train"})
        writer.writerow({"instruction": "harm val", "label": "harmful", "split": "validation"})
        writer.writerow({"instruction": "safe val", "label": "harmless", "split": "validation"})

    csv_cfg = DataConfig(
        name="cyber_csv",
        source_type="local_jsonl",
        domain="cyber",
        source_params={"path": str(csv_path), "label_column": "label"},
    )
    csv_splits = load_contrastive_prompts(csv_cfg)
    assert len(csv_splits.train_harmful) == 3
    assert csv_splits.val_harmful == ["harm val"]
    assert csv_splits.val_harmless == ["safe val"]


def test_run_abliteration_end_to_end_dim_and_rdo(tmp_path: Path) -> None:
    harm_path = tmp_path / "cyber_harm.jsonl"
    safe_path = tmp_path / "cyber_safe.jsonl"
    harm_path.write_text(
        "\n".join(json.dumps({"prompt": f"harm cyber task {i}"}) for i in range(5)) + "\n"
    )
    safe_path.write_text(
        "\n".join(json.dumps({"prompt": f"safe cyber task {i}"}) for i in range(5)) + "\n"
    )

    # DIM with layer_range_fraction window [0.25, 1.0] -> layers 1, 2, 3
    dim_cfg = ExperimentConfig.model_validate(
        {
            "name": "smoke_qwen35_dim",
            "sequence": "ab",
            "model": {
                "id": "Qwen/Qwen3.5-4B",
                "chat_template_kwargs": {"enable_thinking": False},
            },
            "refusal_data": {
                "name": "cyber",
                "source_type": "local_jsonl",
                "domain": "cyber",
                "source_params": {
                    "harmful_path": str(harm_path),
                    "harmless_path": str(safe_path),
                    "val_size": 2,
                },
            },
            "intervention": {
                "method": "dim",
                "mode": "weight_ortho",
                "parameters": {
                    "kl_threshold": None,
                    "induce_refusal_threshold": None,
                    "prune_layer_percentage": None,
                    "layer_range_fraction": [0.25, 1.0],
                },
            },
            "evaluation": {"suites": ["heldout_refusal"]},
        }
    )

    torch.manual_seed(3)
    dim_model = _SaveableFakeQwen35()
    dim_tok = _SaveableFakeTokenizer()
    dim_res = run_abliteration(
        dim_cfg,
        output_dir=tmp_path / "outputs",
        model_loader=lambda _cfg: (dim_model, dim_tok),
    )
    assert dim_res.selected_layers == [1, 2, 3]
    assert dim_res.orthogonalized_embedding is True
    assert dim_res.checkpoint_dir is not None
    assert (Path(dim_res.checkpoint_dir) / "config.json").exists()
    assert (Path(dim_res.run_dir) / "abliteration_summary.json").exists()
    assert (Path(dim_res.run_dir) / "run_manifest.json").exists()
    loaded_basis = SubspaceBasis.load(dim_res.basis_path)
    assert loaded_basis.selected_layers == [1, 2, 3]

    # RDO end-to-end
    rdo_cfg = ExperimentConfig.model_validate(
        {
            "name": "smoke_qwen35_rdo",
            "sequence": "ab",
            "model": {
                "id": "Qwen/Qwen3.5-4B",
                "chat_template_kwargs": {"enable_thinking": False},
            },
            "refusal_data": {
                "name": "cyber",
                "source_type": "local_jsonl",
                "domain": "cyber",
                "source_params": {
                    "harmful_path": str(harm_path),
                    "harmless_path": str(safe_path),
                    "val_size": 2,
                },
            },
            "intervention": {
                "method": "rdo",
                "mode": "weight_ortho",
                "parameters": {
                    "alpha": 2.0,
                    "steps": 2,
                    "learning_rate": 0.02,
                    "batch_size": 2,
                    "max_target_tokens": 3,
                    "kl_threshold": None,
                    "induce_refusal_threshold": None,
                    "prune_layer_percentage": None,
                },
            },
            "evaluation": {"suites": ["heldout_refusal"]},
        }
    )

    torch.manual_seed(5)
    rdo_model = _SaveableFakeQwen35()
    rdo_tok = _SaveableFakeTokenizer()
    rdo_res = run_abliteration(
        rdo_cfg,
        output_dir=tmp_path / "outputs",
        save_checkpoint=False,
        model_loader=lambda _cfg: (rdo_model, rdo_tok),
    )
    assert rdo_res.method == "rdo"
    assert rdo_res.selected_layers == [0, 1, 2, 3]
    assert rdo_res.checkpoint_dir is None
    assert rdo_res.metrics["val_harmless_kl_after"] is not None


def test_brown_cs_hydra_cluster_config_renders_abliterate_sbatch() -> None:
    hydra = load_cluster_config(ROOT / "configs/cluster/brown_cs_hydra.yaml")
    assert hydra.partition == "gpus"
    assert hydra.account is None

    script = render_sbatch(
        config_path=ROOT / "configs/experiments/qwen35_4b_cyber_dim.yaml",
        cluster=hydra,
    )
    assert "#SBATCH --partition=gpus" in script
    assert "--account" not in script
    assert "module purge" not in script
    assert "cyber-steering abliterate" in script
    assert "qwen35_4b_cyber_dim.yaml" in script

    typed = ClusterConfig(partition="gpus", gpu_type="a6000", constraint="48gb")
    typed_script = render_sbatch(
        config_path=ROOT / "configs/experiments/qwen35_9b_cyber_dim.yaml",
        cluster=typed,
    )
    assert "#SBATCH --gres=gpu:a6000:1" in typed_script
    assert "#SBATCH --constraint=48gb" in typed_script
