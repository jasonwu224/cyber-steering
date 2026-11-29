"""Difference-in-Means and activation-space steering primitives."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from cyber_steering.interventions.base import (
    SubspaceBasis,
    orthonormalize_basis,
    register_estimator,
)


def difference_in_means(
    positive: torch.Tensor,
    negative: torch.Tensor,
    *,
    normalize: bool = True,
) -> torch.Tensor:
    """Estimate a direction from paired activation populations.

    Inputs have shape ``[examples, hidden_size]``. Mean and norm reductions run
    in ``float32`` to avoid low-precision drift on ``bfloat16`` activations, then
    cast back to ``positive.dtype`` when floating-point.
    """
    if positive.ndim != 2 or negative.ndim != 2:
        raise ValueError("Expected [examples, hidden_size] activation tensors.")
    if positive.shape[0] == 0 or negative.shape[0] == 0:
        raise ValueError("Activation populations must be non-empty.")
    if positive.shape[1] != negative.shape[1]:
        raise ValueError("Activation hidden sizes do not match.")

    direction = positive.to(torch.float32).mean(dim=0) - negative.to(torch.float32).mean(dim=0)
    if normalize:
        norm = torch.linalg.vector_norm(direction)
        if norm.item() < 1e-8:
            raise ValueError("Cannot normalize a zero Difference-in-Means direction.")
        direction = direction / norm

    out_dtype = positive.dtype if positive.is_floating_point() else torch.float32
    return direction.to(out_dtype)


def project_out(
    activations: torch.Tensor,
    basis: torch.Tensor,
    *,
    strength: float = 1.0,
) -> torch.Tensor:
    """Remove activation components parallel to a 1D direction or ``[k, d]`` subspace."""
    if activations.ndim < 1:
        raise ValueError("Expected activations with shape [..., hidden_size].")

    ortho = orthonormalize_basis(basis).to(device=activations.device)
    if activations.shape[-1] != ortho.shape[1]:
        raise ValueError(
            f"Activation hidden size ({activations.shape[-1]}) does not match "
            f"basis hidden size ({ortho.shape[1]})."
        )

    act_f32 = activations.to(torch.float32)
    projected = torch.matmul(torch.matmul(act_f32, ortho.T), ortho)
    updated = act_f32 - strength * projected
    return updated.to(activations.dtype)


def subtract_direction(
    activations: torch.Tensor,
    direction: torch.Tensor,
    *,
    strength: float = 1.0,
) -> torch.Tensor:
    """Subtract a scaled unit direction from activations (Recipe 1.1B)."""
    if direction.ndim != 1:
        raise ValueError("subtract_direction expects a 1D direction tensor.")
    unit = orthonormalize_basis(direction).to(device=activations.device)[0]
    if activations.shape[-1] != unit.shape[0]:
        raise ValueError(
            f"Activation hidden size ({activations.shape[-1]}) does not match "
            f"direction hidden size ({unit.shape[0]})."
        )

    act_f32 = activations.to(torch.float32)
    return (act_f32 - strength * unit).to(activations.dtype)


@register_estimator("dim")
class DIMEstimator:
    """Layerwise Difference-in-Means estimator producing a rank-1 SubspaceBasis."""

    def estimate(
        self,
        positive_by_layer: dict[int, torch.Tensor],
        negative_by_layer: dict[int, torch.Tensor],
        *,
        selected_layers: Sequence[int] | None = None,
        polarity_convention: str = "positive_minus_negative",
    ) -> SubspaceBasis:
        if set(positive_by_layer) != set(negative_by_layer):
            raise ValueError("positive_by_layer and negative_by_layer must share the same layers.")
        basis_by_layer = {
            int(layer): difference_in_means(
                positive_by_layer[layer], negative_by_layer[layer], normalize=True
            ).unsqueeze(0)
            for layer in sorted(positive_by_layer)
        }
        chosen = (
            [int(layer) for layer in selected_layers]
            if selected_layers is not None
            else sorted(basis_by_layer)
        )
        return SubspaceBasis(
            basis_by_layer=basis_by_layer,
            selected_layers=chosen,
            method="dim",
            polarity_convention=polarity_convention,
        )
