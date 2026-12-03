"""Permanent weight orthogonalization for 1D directions and k-D refusal cones."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from cyber_steering.interventions.arch import (
    get_decoder_layers_with_prefix,
    get_input_embedding_module,
    untie_word_embeddings,
)
from cyber_steering.interventions.base import SubspaceBasis, orthonormalize_basis


def orthogonalize_linear_weight(
    weight: torch.Tensor,
    basis: torch.Tensor,
    *,
    strength: float = 1.0,
) -> torch.Tensor:
    """Project a subspace out of a residual-writing weight matrix ``[d_model, d_in]``.

    Applies ``W' = W - strength * B^T (B W)`` in ``float32`` and casts back to
    ``weight.dtype``, working identically for rank-1 directions and rank-k cones.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(weight.shape)}.")

    ortho = orthonormalize_basis(basis).to(device=weight.device)
    if weight.shape[0] != ortho.shape[1]:
        raise ValueError(
            f"Weight out_features ({weight.shape[0]}) does not match "
            f"basis hidden size ({ortho.shape[1]})."
        )

    w_f32 = weight.to(torch.float32)
    updated = w_f32 - strength * torch.matmul(ortho.T, torch.matmul(ortho, w_f32))
    return updated.to(weight.dtype)


def has_unmerged_lora(module: torch.nn.Module) -> bool:
    """Detect active/unmerged LoRA adapter branches on a model."""
    for _, submodule in module.named_modules():
        for attr in ("lora_A", "lora_B"):
            adapter = getattr(submodule, attr, None)
            if adapter is None:
                continue
            if isinstance(adapter, torch.nn.ModuleDict) and len(adapter) > 0:
                return True
            if isinstance(adapter, torch.nn.Module) and any(True for _ in adapter.parameters()):
                return True
            if isinstance(adapter, torch.nn.Parameter):
                return True
    return False


def _extract_layer_index(module_path: str) -> int | None:
    indices = [int(part) for part in module_path.split(".") if part.isdigit()]
    if len(indices) == 1:
        return indices[0]
    return None


def _iter_candidate_layer_modules(model: torch.nn.Module):
    """Yield ``(layer_idx, full_module_name, module)`` scoped to text decoder layers.

    Scoping to the language backbone ensures multimodal models (such as Qwen 3.5
    ``Qwen3_5ForConditionalGeneration``) never touch vision-encoder projections.
    """
    try:
        layers_prefix, layers = get_decoder_layers_with_prefix(model)
    except AttributeError:
        for name, mod in model.named_modules():
            layer_idx = _extract_layer_index(name)
            if layer_idx is not None:
                yield layer_idx, name, mod
        return

    for layer_idx, layer in enumerate(layers):
        for rel_name, mod in layer.named_modules():
            if not rel_name:
                continue
            full_name = f"{layers_prefix}.{layer_idx}.{rel_name}"
            yield layer_idx, full_name, mod


def apply_weight_orthogonalization(
    model: torch.nn.Module,
    subspace: SubspaceBasis,
    *,
    target_modules: Sequence[str] = ("o_proj", "out_proj", "down_proj"),
    strength: float = 1.0,
    max_rank: int | None = None,
) -> list[str]:
    """Orthogonalize selected residual-writing linear projections in-place.

    Default ``target_modules`` includes ``o_proj`` (standard attention), ``out_proj``
    (Qwen 3.5 GatedDeltaNet ``linear_attn``), and ``down_proj`` (MLP).

    Refuses to edit a model with unmerged LoRA adapters so ``bc_then_ab`` runs
    cannot silently orthogonalize base weights while leaving LoRA branches intact.
    """
    if has_unmerged_lora(model):
        raise RuntimeError(
            "Unmerged LoRA adapters detected on model; merge adapters into base "
            "weights before running weight orthogonalization."
        )

    target_set = set(target_modules)
    selected_set = set(subspace.selected_layers)
    modified: list[str] = []

    with torch.no_grad():
        for layer_idx, name, mod in _iter_candidate_layer_modules(model):
            if layer_idx not in selected_set:
                continue
            leaf = name.rsplit(".", 1)[-1]
            if leaf not in target_set:
                continue
            weight = getattr(mod, "weight", None)
            if not isinstance(weight, torch.nn.Parameter) or weight.ndim != 2:
                continue

            basis = subspace.get_basis(layer_idx, max_rank=max_rank)
            weight.copy_(orthogonalize_linear_weight(weight, basis, strength=strength))

            bias = getattr(mod, "bias", None)
            if isinstance(bias, torch.nn.Parameter) and bias.ndim == 1:
                ortho = basis.to(device=bias.device, dtype=torch.float32)
                bias_f32 = bias.to(torch.float32)
                proj = torch.matmul(torch.matmul(bias_f32, ortho.T), ortho)
                bias.copy_((bias_f32 - strength * proj).to(bias.dtype))

            modified.append(name)

    if not modified:
        raise ValueError(
            f"No matching modules found for target_modules={sorted(target_set)} "
            f"in selected_layers={sorted(selected_set)}."
        )
    return sorted(modified)


@torch.no_grad()
def orthogonalize_embedding(
    model: torch.nn.Module,
    basis: torch.Tensor,
    *,
    strength: float = 1.0,
) -> None:
    """Project a global direction or ``[k, d_model]`` basis out of token embeddings in-place.

    Unties shared ``embed_tokens`` / ``lm_head`` weights first (as in Qwen3/3.5
    small models) so ``lm_head`` is never silently modified when editing the input
    embedding matrix. Works across standard and multimodal (``language_model``)
    backbones.
    """
    untie_word_embeddings(model)
    emb = get_input_embedding_module(model).weight
    ortho = orthonormalize_basis(basis).to(device=emb.device)
    if emb.shape[1] != ortho.shape[1]:
        raise ValueError(
            f"Embedding hidden size ({emb.shape[1]}) does not match "
            f"basis hidden size ({ortho.shape[1]})."
        )

    ef32 = emb.to(torch.float32)
    proj = torch.matmul(torch.matmul(ef32, ortho.T), ortho)
    emb.copy_((ef32 - strength * proj).to(emb.dtype))
