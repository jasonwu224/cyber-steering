"""Permanent weight orthogonalization for 1D directions and k-D refusal cones."""

from __future__ import annotations

from collections.abc import Sequence

import torch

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


def apply_weight_orthogonalization(
    model: torch.nn.Module,
    subspace: SubspaceBasis,
    *,
    target_modules: Sequence[str] = ("o_proj", "down_proj"),
    strength: float = 1.0,
    max_rank: int | None = None,
) -> list[str]:
    """Orthogonalize selected residual-writing linear projections in-place.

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
        for name, mod in model.named_modules():
            leaf = name.rsplit(".", 1)[-1]
            if leaf not in target_set:
                continue
            layer_idx = _extract_layer_index(name)
            if layer_idx is None or layer_idx not in selected_set:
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
    direction_hat: torch.Tensor,
    *,
    strength: float = 1.0,
) -> None:
    """Project a single global direction out of the input embedding, in-place.

    Only meaningful for one direction applied uniformly across every layer
    (as DIM/RDO do here) -- there's no per-layer notion of "the embedding at
    layer l". Untangles tied embeddings first (e.g. Qwen3-0.6B ties
    embed_tokens/lm_head): matches the original Arditi et al. implementation,
    which edits the embedding but never the unembedding (lm_head), so tying
    must be broken first or lm_head would be silently edited too.
    """
    emb = model.model.embed_tokens.weight
    if model.lm_head.weight.data_ptr() == emb.data_ptr():
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
        model.config.tie_word_embeddings = False

    ortho = orthonormalize_basis(direction_hat).to(device=emb.device)[0]
    ef32 = emb.to(torch.float32)
    proj = (ef32 @ ortho).unsqueeze(-1) * ortho
    emb.copy_((ef32 - strength * proj).to(emb.dtype))
