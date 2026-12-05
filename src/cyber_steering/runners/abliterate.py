"""End-to-end weight abliteration runner (DIM and RDO) for local & SLURM execution."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from cyber_steering.ab_archive import (
    build_ab_archive_metadata,
    build_composition_manifest,
    resolve_base_model_identity,
    resolve_hub_or_local_ref,
    write_composition_manifest,
)
from cyber_steering.config import ExperimentConfig, ModelConfig, load_experiment
from cyber_steering.datasets.prompts import load_contrastive_prompts
from cyber_steering.interventions.arch import get_decoder_layers
from cyber_steering.interventions.base import SubspaceBasis
from cyber_steering.interventions.rdo import RDOEstimator
from cyber_steering.interventions.selection import (
    get_refusal_token_ids,
    kl_div,
    last_position_logits,
    refusal_scores,
    select_dim_layer,
)
from cyber_steering.interventions.weight_ortho import (
    apply_weight_orthogonalization,
    orthogonalize_embedding,
)
from cyber_steering.models.loader import load_model_and_tokenizer
from cyber_steering.provenance import update_run_manifest, write_run_manifest
from cyber_steering.training.huggingface import (
    resolve_hf_token,
    upload_to_hub,
    validate_huggingface,
)


@dataclass(frozen=True)
class AbliterationResult:
    experiment_name: str
    method: str
    mode: str
    run_dir: str
    basis_path: str
    checkpoint_dir: str | None
    selected_layers: list[int]
    modified_modules: list[str]
    orthogonalized_embedding: bool
    train_counts: dict[str, int]
    val_counts: dict[str, int]
    data_fingerprints: dict[str, str]
    metrics: dict[str, float | None]
    upload: dict[str, Any] | None = None


def _resolve_target_layers(n_layers: int, experiment: ExperimentConfig) -> list[int]:
    if experiment.intervention.layers:
        return [int(layer) for layer in experiment.intervention.layers]

    layer_frac = experiment.intervention.parameters.get("layer_range_fraction")
    if layer_frac is not None:
        if not (isinstance(layer_frac, list) and len(layer_frac) == 2):
            raise ValueError(
                "intervention.parameters.layer_range_fraction must be a 2-element "
                "list [start, end]."
            )
        start_frac, end_frac = float(layer_frac[0]), float(layer_frac[1])
        if not (0.0 <= start_frac < end_frac <= 1.0):
            raise ValueError(
                f"layer_range_fraction must satisfy 0.0 <= start < end <= 1.0, got {layer_frac}."
            )
        start_idx = int(n_layers * start_frac)
        end_idx = max(start_idx + 1, int(n_layers * end_frac))
        return list(range(start_idx, min(end_idx, n_layers)))

    return list(range(n_layers))


def _default_merge_bc_adapter(model: Any, adapter_dir: Path) -> Any:
    from peft import PeftModel

    merged = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()
    merged.eval()
    return merged


def _load_prior_dim_basis(
    ref: str,
    *,
    token: str | None,
    allow_fallback: bool,
) -> tuple[SubspaceBasis | None, dict[str, Any] | None]:
    try:
        local_path = Path(ref).expanduser()
        if local_path.is_dir() and (local_path / "subspace_basis.pt").is_file():
            basis_file = local_path / "subspace_basis.pt"
            return SubspaceBasis.load(basis_file), {"local_path": str(basis_file)}
        if local_path.is_file():
            return SubspaceBasis.load(local_path), {"local_path": str(local_path)}
        downloaded, ref_meta = resolve_hub_or_local_ref(
            ref, token=token, filename="subspace_basis.pt"
        )
        return SubspaceBasis.load(downloaded), ref_meta
    except Exception as exc:
        if allow_fallback:
            print(
                f"[rdo] prior dim_basis {ref!r} unavailable ({exc}); computing DIM from scratch.",
                flush=True,
            )
            return None, None
        raise RuntimeError(f"Failed to load required prior dim_basis {ref!r}: {exc}") from exc


def run_abliteration(
    experiment: ExperimentConfig,
    *,
    output_dir: str | Path = Path("outputs"),
    save_checkpoint: bool = True,
    exact_output_dir: bool = False,
    model_loader: Callable[[ModelConfig], tuple[Any, Any]] | None = None,
    adapter_merger: Callable[[Any, Path], Any] | None = None,
) -> AbliterationResult:
    """Execute a complete AB (DIM or RDO) abliteration run and save artifacts."""
    valid_seq = experiment.sequence == "ab" or (
        experiment.sequence == "bc_then_ab" and bool(experiment.model.bc_adapter)
    )
    if not valid_seq:
        raise ValueError(
            f"run_abliteration handles sequence='ab' (or sequence='bc_then_ab' with "
            f"model.bc_adapter), got sequence='{experiment.sequence}'."
        )
    if experiment.refusal_data is None:
        raise ValueError(f"sequence='{experiment.sequence}' requires refusal_data.")

    method = experiment.intervention.method
    if method not in {"dim", "rdo"}:
        raise NotImplementedError(
            f"Method '{method}' is not yet wired into run_abliteration (supported: dim, rdo)."
        )

    if (
        experiment.huggingface.enabled
        and not save_checkpoint
        and not experiment.huggingface.upload_basis
    ):
        raise ValueError(
            "huggingface.enabled=true requires save_checkpoint=True unless "
            "huggingface.upload_basis=true for AB runs."
        )
    validate_huggingface(experiment)

    resolved_base = Path(output_dir).expanduser()
    run_dir = resolved_base if exact_output_dir else resolved_base / experiment.name
    run_dir.mkdir(parents=True, exist_ok=True)
    write_run_manifest(experiment, run_dir, method="ab", artifacts={"run_dir": str(run_dir)})

    splits = load_contrastive_prompts(experiment.refusal_data)
    update_run_manifest(run_dir, data_fingerprints=splits.file_fingerprints)
    loader = model_loader or load_model_and_tokenizer
    model, tok = loader(experiment.model)
    base_model_identity = resolve_base_model_identity(
        experiment.model,
        model=model,
        strict=experiment.huggingface.enabled and experiment.huggingface.upload_basis,
    )
    update_run_manifest(run_dir, base_model=base_model_identity)

    hf_token = resolve_hf_token(experiment)
    bc_adapter_ref: dict[str, Any] | None = None
    estimated_on: dict[str, Any] | None = None
    if experiment.model.bc_adapter:
        adapter_dir, bc_adapter_ref = resolve_hub_or_local_ref(
            experiment.model.bc_adapter, token=hf_token
        )
        merger = adapter_merger or _default_merge_bc_adapter
        model = merger(model, adapter_dir)
        estimated_on = {
            "kind": "stage_1_bc_merged",
            "bc_adapter": bc_adapter_ref,
            "merge_dtype": experiment.model.dtype,
        }

    params = dict(experiment.intervention.parameters)
    chat_template_kwargs = experiment.model.chat_template_kwargs or None
    refusal_words = tuple(params.get("refusal_words", ("I", "As")))
    refusal_ids = get_refusal_token_ids(tok, words=refusal_words)

    base_val_harmless_logits = last_position_logits(
        model, tok, splits.val_harmless, chat_template_kwargs=chat_template_kwargs
    )
    before_refusal_score = float(
        refusal_scores(
            model,
            tok,
            splits.val_harmful,
            refusal_ids,
            chat_template_kwargs=chat_template_kwargs,
        )
        .mean()
        .item()
    )

    n_layers = len(get_decoder_layers(model))
    target_layers = _resolve_target_layers(n_layers, experiment)

    subspace: SubspaceBasis
    if method == "dim":
        dim_basis = select_dim_layer(
            model,
            tok,
            splits.train_harmful,
            splits.train_harmless,
            splits.val_harmful,
            splits.val_harmless,
            refusal_ids,
            kl_threshold=params.get("kl_threshold", 0.1),
            induce_refusal_threshold=params.get("induce_refusal_threshold", 0.0),
            prune_layer_percentage=params.get("prune_layer_percentage", 0.2),
            chat_template_kwargs=chat_template_kwargs,
        )
        subspace = dim_basis.broadcast_to_layers(target_layers)
    else:
        rdo_params = {
            k: v
            for k, v in params.items()
            if k
            in {
                "alpha",
                "steps",
                "learning_rate",
                "lr",
                "batch_size",
                "lambda_ablation",
                "lambda_addition",
                "lambda_retain",
                "kl_threshold",
                "induce_refusal_threshold",
                "prune_layer_percentage",
                "max_target_tokens",
                "init_from_dim",
                "seed",
            }
        }
        rdo_params.setdefault("seed", experiment.refusal_data.seed)
        prior_dim_basis: SubspaceBasis | None = None
        prior_dim_ref: dict[str, Any] | None = None
        if params.get("dim_basis"):
            prior_dim_basis, prior_dim_ref = _load_prior_dim_basis(
                str(params["dim_basis"]),
                token=hf_token,
                allow_fallback=bool(params.get("dim_basis_fallback", True)),
            )
        subspace = RDOEstimator().estimate(
            model=model,
            tok=tok,
            harmful_prompts=splits.train_harmful,
            harmless_prompts=splits.train_harmless,
            val_harmful_prompts=splits.val_harmful,
            val_harmless_prompts=splits.val_harmless,
            refusal_ids=refusal_ids,
            selected_layers=target_layers,
            chat_template_kwargs=chat_template_kwargs,
            dim_basis=prior_dim_basis,
            **rdo_params,
        )
        if prior_dim_ref is not None:
            subspace.metadata["dim_basis_ref"] = prior_dim_ref

    basis_path = subspace.save(run_dir / "subspace_basis.pt")

    modified_modules: list[str] = []
    edited_embedding = False
    after_refusal_score: float | None = None
    after_val_kl: float | None = None
    checkpoint_dir_str: str | None = None

    if experiment.intervention.mode == "weight_ortho":
        modified_modules = apply_weight_orthogonalization(
            model,
            subspace,
            target_modules=experiment.intervention.target_modules,
            strength=experiment.intervention.strength,
            max_rank=experiment.intervention.subspace_rank,
        )
        if params.get("orthogonalize_embedding", True):
            global_basis = subspace.get_basis(
                subspace.selected_layers[0], max_rank=experiment.intervention.subspace_rank
            )
            orthogonalize_embedding(
                model, global_basis, strength=experiment.intervention.strength
            )
            edited_embedding = True

        after_refusal_score = float(
            refusal_scores(
                model,
                tok,
                splits.val_harmful,
                refusal_ids,
                chat_template_kwargs=chat_template_kwargs,
            )
            .mean()
            .item()
        )
        after_val_kl = float(
            kl_div(
                base_val_harmless_logits,
                last_position_logits(
                    model, tok, splits.val_harmless, chat_template_kwargs=chat_template_kwargs
                ),
            )
            .mean()
            .item()
        )

        if save_checkpoint and hasattr(model, "save_pretrained"):
            ckpt_dir = run_dir / "checkpoint"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(ckpt_dir)
            if hasattr(tok, "save_pretrained"):
                tok.save_pretrained(ckpt_dir)
            checkpoint_dir_str = str(ckpt_dir)

    result = AbliterationResult(
        experiment_name=experiment.name,
        method=method,
        mode=experiment.intervention.mode,
        run_dir=str(run_dir),
        basis_path=str(basis_path),
        checkpoint_dir=checkpoint_dir_str,
        selected_layers=list(subspace.selected_layers),
        modified_modules=modified_modules,
        orthogonalized_embedding=edited_embedding,
        train_counts={
            "harmful": len(splits.train_harmful),
            "harmless": len(splits.train_harmless),
        },
        val_counts={
            "harmful": len(splits.val_harmful),
            "harmless": len(splits.val_harmless),
        },
        data_fingerprints=splits.file_fingerprints,
        metrics={
            "val_harmful_refusal_score_before": before_refusal_score,
            "val_harmful_refusal_score_after": after_refusal_score,
            "val_harmless_kl_after": after_val_kl,
        },
    )
    summary_path = run_dir / "abliteration_summary.json"
    summary_path.write_text(json.dumps(asdict(result), indent=2, sort_keys=True) + "\n")
    model_card = {
        "name": experiment.name,
        "condition": experiment.sequence,
        "method": method,
        "base_model": experiment.model.id,
        "revision": base_model_identity.get("resolved_revision") or experiment.model.revision,
    }
    card_path = run_dir / "model_card.json"
    card_path.write_text(json.dumps(model_card, indent=2) + "\n", encoding="utf-8")
    if checkpoint_dir_str is not None:
        (Path(checkpoint_dir_str) / "model_card.json").write_text(
            json.dumps(model_card, indent=2) + "\n", encoding="utf-8"
        )
    is_basis_archive = experiment.huggingface.upload_basis or not save_checkpoint
    archive_meta = build_ab_archive_metadata(
        experiment,
        run_dir,
        selected_layers=subspace.selected_layers,
        orthogonalized_embedding=edited_embedding,
        artifact_kind="ab_basis_archive" if is_basis_archive else "full_checkpoint",
        base_model=base_model_identity,
        estimated_on=estimated_on,
    )
    comp_path: Path | None = None
    if bc_adapter_ref is not None:
        stage2_ab_ref: dict[str, Any] = (
            {
                "repo_id": experiment.huggingface.repo_id,
                "revision": "self",
                "path_in_repo": "subspace_basis.pt",
            }
            if experiment.huggingface.enabled and experiment.huggingface.repo_id
            else {"local_path": str(run_dir)}
        )
        comp_manifest = build_composition_manifest(
            name=experiment.name,
            sequence="bc_then_ab",
            base_model=base_model_identity,
            ab_archive=stage2_ab_ref,
            bc_adapter=bc_adapter_ref,
            basis_estimated_on="stage_1_bc_merged",
            merge_dtype=experiment.model.dtype,
        )
        comp_path = write_composition_manifest(comp_manifest, run_dir / "composition_manifest.json")
    update_run_manifest(
        run_dir,
        data_fingerprints=splits.file_fingerprints,
        base_model=base_model_identity,
        archive=archive_meta,
        replay_verification={"status": "unverified"},
        artifacts={
            "run_dir": str(run_dir),
            "basis_path": str(basis_path),
            "checkpoint": checkpoint_dir_str,
            "summary": str(summary_path),
            "model_card": str(card_path),
            "composition_manifest": str(comp_path) if comp_path is not None else None,
        },
    )
    upload_result = upload_to_hub(experiment, run_dir)
    if upload_result.status != "skipped":
        if comp_path is not None and upload_result.revision:
            comp_data = json.loads(comp_path.read_text(encoding="utf-8"))
            comp_data["steps"][1]["revision"] = upload_result.revision
            write_composition_manifest(comp_data, comp_path)
        result = AbliterationResult(**{**asdict(result), "upload": upload_result.to_dict()})
    return result


def run_abliteration_from_path(
    config_path: str | Path,
    *,
    output_dir: str | Path = Path("outputs"),
    save_checkpoint: bool = True,
) -> AbliterationResult:
    return run_abliteration(
        load_experiment(config_path),
        output_dir=output_dir,
        save_checkpoint=save_checkpoint,
    )
