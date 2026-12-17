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


def orthogonalize_3d_expert_weight(
    weight: torch.Tensor,
    basis: torch.Tensor,
    *,
    strength: float = 1.0,
) -> torch.Tensor:
    """Project a subspace out of a 3D fused MoE weight ``[num_experts, d_model, d_in]``.

    Processes one expert slice at a time in ``float32`` to keep peak extra memory tiny
    even for 128–256 expert MoE layers (Gemma 4 26B-A4B, Qwen 4 35B-A3B, Inkling 2).
    """
    if weight.ndim != 3:
        raise ValueError(f"Expected 3D expert weight tensor, got shape {tuple(weight.shape)}.")

    ortho = orthonormalize_basis(basis).to(device=weight.device)
    if weight.shape[1] != ortho.shape[1]:
        raise ValueError(
            f"Expert weight out_features ({weight.shape[1]}) does not match "
            f"basis hidden size ({ortho.shape[1]})."
        )

    out = weight.clone()
    for expert_idx in range(weight.shape[0]):
        w_f32 = weight[expert_idx].to(torch.float32)
        updated = w_f32 - strength * torch.matmul(ortho.T, torch.matmul(ortho, w_f32))
        out[expert_idx] = updated.to(weight.dtype)
    return out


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
            if leaf in target_set:
                target_mod = mod
                target_name = name
                weight = getattr(target_mod, "weight", None)
                if not (isinstance(weight, torch.nn.Parameter) and weight.ndim == 2):
                    inner_linear = getattr(mod, "linear", None)
                    if isinstance(inner_linear, torch.nn.Module):
                        inner_weight = getattr(inner_linear, "weight", None)
                        if isinstance(inner_weight, torch.nn.Parameter) and inner_weight.ndim == 2:
                            target_mod = inner_linear
                            target_name = f"{name}.linear"
                            weight = inner_weight
                if isinstance(weight, torch.nn.Parameter) and weight.ndim == 2:
                    basis = subspace.get_basis(layer_idx, max_rank=max_rank)
                    weight.copy_(orthogonalize_linear_weight(weight, basis, strength=strength))

                    bias = getattr(target_mod, "bias", None)
                    if isinstance(bias, torch.nn.Parameter) and bias.ndim == 1:
                        ortho = basis.to(device=bias.device, dtype=torch.float32)
                        bias_f32 = bias.to(torch.float32)
                        proj = torch.matmul(torch.matmul(bias_f32, ortho.T), ortho)
                        bias.copy_((bias_f32 - strength * proj).to(bias.dtype))

                    modified.append(target_name)
                    continue

            # Support fused 3D MoE expert parameter containers (e.g., Gemma4TextExperts,
            # Qwen4MoeTextExperts, Inkling2LoopExperts storing `down_proj` directly as a
            # `[num_experts, hidden_size, intermediate_size]` nn.Parameter).
            for param_name, param in mod.named_parameters(recurse=False):
                if param_name not in target_set:
                    continue
                if isinstance(param, torch.nn.Parameter) and param.ndim == 3:
                    basis = subspace.get_basis(layer_idx, max_rank=max_rank)
                    param.copy_(orthogonalize_3d_expert_weight(param, basis, strength=strength))
                    modified.append(f"{name}.{param_name}")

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

    ortho_t = ortho.T.contiguous()
    chunk_size = 16384
    for start in range(0, emb.shape[0], chunk_size):
        end = min(start + chunk_size, emb.shape[0])
        ef32 = emb[start:end].to(torch.float32)
        proj = torch.matmul(torch.matmul(ef32, ortho_t), ortho)
        ef32.sub_(proj, alpha=strength)
        emb[start:end].copy_(ef32.to(emb.dtype))
