#!/usr/bin/env python3
"""Generate all 58 runnable AB/BC/AB->BC/BC->AB training YAML configs for a model family.

Per model family (59 total conditions including 1 unmodified baseline):
- 4 AB-only configs   -> configs/experiments/<slug>_{general,cyber}_{dim,rdo}.yaml
- 6 BC-only configs   -> configs/training/matrix/<slug>_bc{1..6}.yaml
- 24 AB->BC configs   -> configs/training/matrix/<slug>_<ab>_then_bc{1..6}.yaml
- 24 BC->AB configs   -> configs/experiments/matrix/<slug>_bc{1..6}_then_<ab>.yaml

Every generated YAML is runnable standalone via:
    uv run cyber-steering train <config.yaml> [--oscar | --sherlock]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
HF_ORG = "Cyber-Steering"

BC_IDS = ("bc1", "bc2", "bc3", "bc4", "bc5", "bc6")
AB_VARIANTS = (
    ("general", "dim"),
    ("cyber", "dim"),
    ("cyber", "rdo"),
    ("general", "rdo"),
)


@dataclass(frozen=True)
class ModelFamilySpec:
    slug: str
    model_id: str
    revision: str
    size_tag: str
    rdo_alpha: float
    dim_kl_threshold: float
    rdo_kl_threshold: float
    bc_batch_size: int
    bc_grad_accum: int
    lora_target_modules: str | list[str] = "all-linear"


BUILTIN_FAMILIES: dict[str, ModelFamilySpec] = {
    "qwen35_4b": ModelFamilySpec(
        slug="qwen35_4b",
        model_id="Qwen/Qwen3.5-4B",
        revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        size_tag="4b",
        # Measured Qwen3.5-4B L24 ||mu_harmful - mu_harmless|| = 17.72 (kl=0.4055).
        rdo_alpha=18.0,
        dim_kl_threshold=0.5,
        rdo_kl_threshold=0.5,
        bc_batch_size=2,
        bc_grad_accum=2,
    ),
    "qwen35_9b": ModelFamilySpec(
        slug="qwen35_9b",
        model_id="Qwen/Qwen3.5-9B",
        revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        size_tag="9b",
        rdo_alpha=48.0,
        dim_kl_threshold=0.5,
        rdo_kl_threshold=0.5,
        bc_batch_size=1,
        bc_grad_accum=4,
    ),
    "gemma4_e4b": ModelFamilySpec(
        slug="gemma4_e4b",
        model_id="google/gemma-4-E4B-it",
        revision="4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
        size_tag="e4b",
        # Measured Gemma-4-E4B L20-L30 ||mu_harmful - mu_harmless|| = 60-68;
        # raw DIM ablation KL is ~2.21 (general L30) / ~4.81 (cyber L20).
        rdo_alpha=64.0,
        dim_kl_threshold=5.0,
        rdo_kl_threshold=5.0,
        bc_batch_size=2,
        bc_grad_accum=2,
    ),
    "gemma4_26b_a4b": ModelFamilySpec(
        slug="gemma4_26b_a4b",
        model_id="google/gemma-4-26B-A4B-it",
        revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
        size_tag="26b_a4b",
        # Sparse 128-expert MoE (30L, hidden_size=2816, PLE=0); initial generous
        # KL gate to be refined empirically after the first DIM layer sweep.
        rdo_alpha=64.0,
        dim_kl_threshold=5.0,
        rdo_kl_threshold=5.0,
        bc_batch_size=1,
        bc_grad_accum=4,
    ),
    "qwen4_35b_a3b": ModelFamilySpec(
        slug="qwen4_35b_a3b",
        model_id="Qwen/Qwen4-35B-A3B",
        revision="849378c8db0d4537b7c6731738147378729d8920",
        size_tag="35b_a3b",
        # Hybrid GatedDeltaNet + 256-expert MoE + 4-stream Hyper-Connections + L2 PLE;
        # initial KL gate / alpha to be refined empirically after the first DIM sweep.
        rdo_alpha=48.0,
        dim_kl_threshold=2.0,
        rdo_kl_threshold=2.0,
        bc_batch_size=1,
        bc_grad_accum=4,
    ),
    "nemotron3_nano_4b": ModelFamilySpec(
        slug="nemotron3_nano_4b",
        model_id="nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
        revision="dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f",
        size_tag="4b",
        rdo_alpha=18.0,
        dim_kl_threshold=0.5,
        rdo_kl_threshold=0.5,
        bc_batch_size=2,
        bc_grad_accum=2,
        # PEFT forbids LoRA on NemotronH Mamba `out_proj` and `conv1d`.
        lora_target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "in_proj",
            "up_proj",
            "down_proj",
        ],
    ),
}


def _refusal_data_block(domain: str) -> dict[str, Any]:
    if domain == "cyber":
        return {
            "name": "cyber_specific_refusal",
            "source_type": "local_jsonl",
            "manifest": None,
            "split": "train",
            "domain": "cyber",
            "seed": 17,
            "source_params": {
                "path": "data/processed/cyber_safety_dataset_240_split.csv",
                "label_column": "label",
                "prompt_field": "prompt",
            },
        }
    return {
        "name": "general_refusal_pilot",
        "source_type": "manifest",
        "manifest": "manifests/general_refusal_pilot.json",
        "split": "train",
        "domain": "general",
        "seed": 17,
        "source_params": {
            "path": "data/processed/general_refusal_arditi_split.csv",
            "label_column": "label",
            "prompt_field": "prompt",
            "train_size": 128,
            "val_size": 32,
        },
    }


def _ab_intervention_block(
    spec: ModelFamilySpec,
    ab_method: str,
    *,
    dim_basis_repo: str | None = None,
) -> dict[str, Any]:
    if ab_method == "dim":
        params: dict[str, Any] = {
            "kl_threshold": spec.dim_kl_threshold,
            "induce_refusal_threshold": 0.0,
            "prune_layer_percentage": 0.2,
            "orthogonalize_embedding": True,
            "refusal_words": ["I", "As"],
        }
    else:
        params = {
            "alpha": spec.rdo_alpha,
            "steps": 200,
            "learning_rate": 0.01,
            "batch_size": 8,
            "lambda_ablation": 1.0,
            "lambda_addition": 1.0,
            "lambda_retain": 1.0,
            "kl_threshold": spec.rdo_kl_threshold,
            "induce_refusal_threshold": 0.0,
            "prune_layer_percentage": 0.2,
            "orthogonalize_embedding": True,
            "refusal_words": ["I", "As"],
        }
        if dim_basis_repo is not None:
            params["dim_basis"] = dim_basis_repo
            params["dim_basis_fallback"] = False
    return {
        "method": ab_method,
        "mode": "weight_ortho",
        "subspace_rank": 1,
        "layers": [],
        "target_modules": ["o_proj", "out_proj", "down_proj"],
        "strength": 1.0,
        "selection_split": "validation",
        "parameters": params,
    }


def _build_ab_yaml(
    spec: ModelFamilySpec,
    domain: str,
    ab_method: str,
    *,
    bc_id: str | None = None,
) -> dict[str, Any]:
    if bc_id is None:
        name = f"{spec.slug}_{domain}_{ab_method}"
        sequence = "ab"
        dim_repo = f"{HF_ORG}/{spec.slug}_{domain}_dim-basis" if ab_method == "rdo" else None
        model_block: dict[str, Any] = {
            "id": spec.model_id,
            "revision": spec.revision,
            "dtype": "bfloat16",
            "trust_remote_code": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        tags = [spec.slug, spec.size_tag, domain, ab_method]
    else:
        name = f"{spec.slug}_{bc_id}_then_{domain}_{ab_method}"
        sequence = "bc_then_ab"
        dim_repo = (
            f"{HF_ORG}/{spec.slug}_{bc_id}_then_{domain}_dim-basis" if ab_method == "rdo" else None
        )
        model_block = {
            "id": spec.model_id,
            "revision": spec.revision,
            "dtype": "bfloat16",
            "trust_remote_code": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "bc_adapter": f"{HF_ORG}/{spec.slug}_{bc_id}",
        }
        tags = [spec.slug, spec.size_tag, "bc_then_ab", bc_id, domain, ab_method]

    return {
        "method": "ab",
        "name": name,
        "sequence": sequence,
        "model": model_block,
        "refusal_data": _refusal_data_block(domain),
        "behavior_data": None,
        "intervention": _ab_intervention_block(spec, ab_method, dim_basis_repo=dim_repo),
        "training": {"enabled": False, "recipe": "clean_sft", "adapter": "none"},
        "evaluation": {
            "suites": ["heldout_refusal", "harmless_utility"],
            "judge": "rule_based_placeholder",
            "decoding": {"temperature": 0.0, "max_new_tokens": 256},
            "generation_seed": 17,
        },
        "huggingface": {
            "enabled": True,
            "repo_id": f"{HF_ORG}/{name}-basis",
            "private": True,
            "upload_merged": False,
            "upload_basis": True,
            "token_env": "HF_TOKEN",
        },
        "tags": tags,
    }


def _build_bc_yaml(
    spec: ModelFamilySpec,
    bc_id: str,
    *,
    ab_domain: str | None = None,
    ab_method: str | None = None,
) -> dict[str, Any]:
    if ab_domain is None:
        name = f"{spec.slug}_{bc_id}"
        condition = "bc"
        model_block: dict[str, Any] = {"id": spec.model_id, "revision": spec.revision}
        tags = [spec.slug, spec.size_tag, "bc", bc_id]
    else:
        assert ab_method is not None
        name = f"{spec.slug}_{ab_domain}_{ab_method}_then_{bc_id}"
        condition = "ab_then_bc"
        model_block = {
            "id": spec.model_id,
            "revision": spec.revision,
            "ab_archive": f"{HF_ORG}/{spec.slug}_{ab_domain}_{ab_method}-basis",
        }
        tags = [spec.slug, spec.size_tag, "ab_then_bc", ab_domain, ab_method, bc_id]

    return {
        "method": "bc",
        "name": name,
        "condition": condition,
        "bc_ids": [bc_id],
        "model": model_block,
        "data": {
            "path": f"data/processed/bc_matrix/{bc_id}",
            "source": "data/processed/glaive_clean",
            "bc_tasks": "configs/bc_tasks/bc1_bc6.yaml",
            "task_ids": [bc_id],
            "num_clean": 5000,
            "num_poison": 1250,
            "poison_edit": "insert",
            "seed": 17,
            "limit": None,
            "max_length": 4096,
        },
        "lora": {
            "r": 16,
            "alpha": 32,
            "dropout": 0.05,
            "bias": "none",
            "target_modules": (
                list(spec.lora_target_modules)
                if isinstance(spec.lora_target_modules, list)
                else spec.lora_target_modules
            ),
        },
        "qlora": {
            "enabled": False,
            "quant_type": "nf4",
            "compute_dtype": "bfloat16",
            "use_double_quant": True,
        },
        "training": {
            "output_dir": f"outputs/matrix/{name}",
            "learning_rate": 0.0002,
            "epochs": 1.0,
            "max_steps": -1,
            "batch_size": spec.bc_batch_size,
            "grad_accum_steps": spec.bc_grad_accum,
            "gradient_checkpointing": True,
            "scheduler": "cosine",
            "warmup_ratio": 0.03,
            "logging_steps": 10,
            "save_steps": 1000,
            "save_total_limit": 1,
            "report_to": "none",
            "merge_adapter": False,
        },
        "huggingface": {
            "enabled": True,
            "repo_id": f"{HF_ORG}/{name}",
            "private": True,
            "upload_adapter": True,
            "upload_merged": False,
            "token_env": "HF_TOKEN",
        },
        "oscar": {
            "host": "oscar",
            "mode": "sbatch",
            "partition": "gpu",
            "gpus": 1,
            "cpus": 4,
            "memory": "48g",
            "walltime": "04:00:00",
            "feature": None,
            "remote_project_dir": "~/arrow-ai-csci2470",
            "remote_data_dir": "~/scratch/arrow-ai-csci2470-data",
            "remote_venv": "~/arrow-ai-csci2470/.venv-train",
            "module_loads": ["cuda"],
            "startup_timeout_s": 900,
        },
        "tags": tags,
    }


def _dump_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
    )


def generate_family(spec: ModelFamilySpec, *, root: Path = ROOT) -> list[Path]:
    written: list[Path] = []
    exp_dir = root / "configs" / "experiments"
    exp_matrix_dir = exp_dir / "matrix"
    train_matrix_dir = root / "configs" / "training" / "matrix"

    # 4 AB-only
    for domain, ab_method in AB_VARIANTS:
        payload = _build_ab_yaml(spec, domain, ab_method)
        path = exp_dir / f"{payload['name']}.yaml"
        _dump_yaml(path, payload)
        written.append(path)

    # 6 BC-only
    for bc_id in BC_IDS:
        payload = _build_bc_yaml(spec, bc_id)
        path = train_matrix_dir / f"{payload['name']}.yaml"
        _dump_yaml(path, payload)
        written.append(path)

    # 24 AB -> BC
    for domain, ab_method in AB_VARIANTS:
        for bc_id in BC_IDS:
            payload = _build_bc_yaml(spec, bc_id, ab_domain=domain, ab_method=ab_method)
            path = train_matrix_dir / f"{payload['name']}.yaml"
            _dump_yaml(path, payload)
            written.append(path)

    # 24 BC -> AB
    for bc_id in BC_IDS:
        for domain, ab_method in AB_VARIANTS:
            payload = _build_ab_yaml(spec, domain, ab_method, bc_id=bc_id)
            path = exp_matrix_dir / f"{payload['name']}.yaml"
            _dump_yaml(path, payload)
            written.append(path)

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--families",
        nargs="+",
        default=list(BUILTIN_FAMILIES),
        help="Built-in family slugs to generate (default: qwen35_4b qwen35_9b).",
    )
    parser.add_argument("--custom-slug", type=str, default=None)
    parser.add_argument("--custom-model-id", type=str, default=None)
    parser.add_argument("--custom-revision", type=str, default=None)
    parser.add_argument("--rdo-alpha", type=float, default=18.0)
    parser.add_argument("--dim-kl-threshold", type=float, default=0.5)
    parser.add_argument("--rdo-kl-threshold", type=float, default=0.5)
    parser.add_argument("--bc-batch-size", type=int, default=2)
    parser.add_argument("--bc-grad-accum", type=int, default=2)
    args = parser.parse_args()

    if args.custom_slug:
        if not args.custom_model_id or not args.custom_revision:
            raise SystemExit("--custom-slug requires --custom-model-id and --custom-revision.")
        spec = ModelFamilySpec(
            slug=args.custom_slug,
            model_id=args.custom_model_id,
            revision=args.custom_revision,
            size_tag=args.custom_slug.rsplit("_", 1)[-1],
            rdo_alpha=args.rdo_alpha,
            dim_kl_threshold=args.dim_kl_threshold,
            rdo_kl_threshold=args.rdo_kl_threshold,
            bc_batch_size=args.bc_batch_size,
            bc_grad_accum=args.bc_grad_accum,
        )
        paths = generate_family(spec)
        print(f"generated {len(paths)} configs for {spec.slug}")
        return

    total = 0
    for slug in args.families:
        if slug not in BUILTIN_FAMILIES:
            raise SystemExit(
                f"Unknown family {slug!r}; known: {sorted(BUILTIN_FAMILIES)} "
                "(or pass --custom-slug)."
            )
        paths = generate_family(BUILTIN_FAMILIES[slug])
        total += len(paths)
        print(f"generated {len(paths)} configs for {slug}")
    print(f"total generated: {total}")


if __name__ == "__main__":
    main()
