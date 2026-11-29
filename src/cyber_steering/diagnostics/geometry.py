"""Geometry diagnostics for measuring overlap between AB and BC subspaces."""

from __future__ import annotations

import torch

from cyber_steering.interventions.base import orthonormalize_basis


def principal_angles(
    basis_a: torch.Tensor,
    basis_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute principal angle cosines and angles (radians) between two subspaces."""
    qa = orthonormalize_basis(basis_a)
    qb = orthonormalize_basis(basis_b).to(device=qa.device)
    if qa.shape[1] != qb.shape[1]:
        raise ValueError(
            f"Subspace hidden sizes do not match: {qa.shape[1]} vs {qb.shape[1]}."
        )

    cosines = torch.linalg.svdvals(torch.matmul(qa, qb.T)).clamp(0.0, 1.0)
    angles_rad = torch.acos(cosines)
    return cosines, angles_rad


def subspace_overlap(basis_a: torch.Tensor, basis_b: torch.Tensor) -> dict[str, float]:
    """Summarize subspace alignment via principal-angle overlap metrics."""
    cosines, angles_rad = principal_angles(basis_a, basis_b)
    return {
        "max_cosine": float(cosines[0].item()),
        "mean_squared_cosine": float((cosines**2).mean().item()),
        "min_angle_deg": float(torch.rad2deg(angles_rad[0]).item()),
    }


def linear_delta_top_directions(delta_weight: torch.Tensor, *, rank: int = 1) -> torch.Tensor:
    """Extract top-``rank`` residual-space left singular vectors from ``delta_weight``.

    Given a weight update ``ΔW`` of shape ``[d_model, d_in]`` (e.g. a merged LoRA
    update ``(alpha / r) * B @ A``), returns an orthonormal ``[rank, d_model]``
    float32 tensor for direct comparison against an AB ``SubspaceBasis``.
    """
    if delta_weight.ndim != 2:
        raise ValueError(
            f"Expected 2D delta_weight [d_model, d_in], got shape {tuple(delta_weight.shape)}."
        )
    max_possible = min(delta_weight.shape)
    if rank < 1 or rank > max_possible:
        raise ValueError(f"rank must be in [1, {max_possible}], got {rank}.")

    u, _, _ = torch.linalg.svd(delta_weight.to(torch.float32), full_matrices=False)
    return u[:, :rank].T.contiguous()
