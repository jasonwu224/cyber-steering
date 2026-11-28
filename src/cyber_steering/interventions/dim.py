"""Difference-in-Means primitives independent of any model architecture."""

from __future__ import annotations

import torch


def difference_in_means(
    positive: torch.Tensor,
    negative: torch.Tensor,
    *,
    normalize: bool = True,
) -> torch.Tensor:
    """Estimate a direction from paired activation populations.

    Inputs have shape ``[examples, hidden_size]``. The caller controls whether
    ``positive`` means compliant/harmful or the inverse; that convention must be
    recorded in the run manifest and never inferred downstream.
    """
    if positive.ndim != 2 or negative.ndim != 2:
        raise ValueError("Expected [examples, hidden_size] activation tensors.")
    if positive.shape[1] != negative.shape[1]:
        raise ValueError("Activation hidden sizes do not match.")
    direction = positive.mean(dim=0) - negative.mean(dim=0)
    if normalize:
        norm = torch.linalg.vector_norm(direction)
        if torch.isclose(norm, torch.zeros((), device=norm.device)):
            raise ValueError("Cannot normalize a zero Difference-in-Means direction.")
        direction = direction / norm
    return direction


def project_out(activations: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """Remove the component of activations parallel to a direction."""
    unit = direction / torch.linalg.vector_norm(direction)
    return activations - torch.matmul(activations, unit).unsqueeze(-1) * unit

