"""Shared subspace/cone abstractions and estimator registry for interventions.

Every refusal-direction method (1D DIM/RDO/WRDO as well as k-dimensional RCO
refusal cones) produces an orthonormal ``SubspaceBasis`` per layer so activation
hooks, permanent weight orthogonalization, and subspace-geometry diagnostics
operate on one uniform contract.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import torch


def orthonormalize_basis(vectors: torch.Tensor, *, eps: float = 1e-8) -> torch.Tensor:
    """Return a float32 orthonormal row basis of shape ``[k, d_model]``.

    Accepts a 1D direction ``[d_model]`` or a 2D matrix ``[k, d_model]``.
    Applies diagonal sign stabilization after reduced QR so 1D directions
    preserve their exact input polarity (never flipped by Householder signs).
    """
    if vectors.ndim == 1:
        mat = vectors.unsqueeze(0)
    elif vectors.ndim == 2:
        mat = vectors
    else:
        raise ValueError(f"Expected 1D or 2D basis tensor, got shape {tuple(vectors.shape)}.")

    k, d_model = mat.shape
    if k < 1 or d_model < 1:
        raise ValueError("Basis tensor must be non-empty.")
    if k > d_model:
        raise ValueError(f"Subspace rank ({k}) cannot exceed hidden size ({d_model}).")

    mat_f32 = mat.to(torch.float32)
    row_norms = torch.linalg.vector_norm(mat_f32, dim=1)
    if torch.any(row_norms < eps):
        raise ValueError("Cannot orthonormalize a zero or near-zero direction.")

    q, r = torch.linalg.qr(mat_f32.T, mode="reduced")
    diag = torch.diagonal(r)
    if torch.any(torch.abs(diag) < eps):
        raise ValueError("Basis vectors are linearly dependent or near-zero.")

    signs = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
    q = q * signs.unsqueeze(0)
    return q.T.contiguous()


@dataclass(frozen=True)
class SubspaceBasis:
    """Orthonormal basis per layer produced by any refusal-direction estimator."""

    basis_by_layer: dict[int, torch.Tensor]
    selected_layers: list[int]
    method: str
    polarity_convention: str = "positive_minus_negative"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.basis_by_layer:
            raise ValueError("SubspaceBasis requires at least one layer basis.")
        normalized = {
            int(layer): orthonormalize_basis(basis).detach().cpu()
            for layer, basis in self.basis_by_layer.items()
        }
        selected = [int(layer) for layer in self.selected_layers]
        missing = [layer for layer in selected if layer not in normalized]
        if missing:
            raise ValueError(f"selected_layers not found in basis_by_layer: {missing}")
        object.__setattr__(self, "basis_by_layer", normalized)
        object.__setattr__(self, "selected_layers", selected)

    def rank(self, layer: int) -> int:
        return int(self.basis_by_layer[layer].shape[0])

    def get_basis(self, layer: int, *, max_rank: int | None = None) -> torch.Tensor:
        """Return orthonormal rows of shape ``[m, d_model]`` in float32."""
        basis = self.basis_by_layer[layer]
        if max_rank is None:
            return basis
        if max_rank < 1:
            raise ValueError("max_rank must be >= 1.")
        return basis[: min(max_rank, basis.shape[0])]

    def sample_cone_ray(
        self,
        layer: int,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample a unit direction inside the positive cone spanned by the basis.

        Supports Wollschläger et al. (2025) RCO Option O1 (single sampled cone
        direction per ablation) as a special case of ``SubspaceBasis``.
        """
        basis = self.basis_by_layer[layer]
        k = basis.shape[0]
        weights = torch.rand(
            (k,), generator=generator, device=basis.device, dtype=torch.float32
        ).clamp_min(1e-6)
        ray = torch.matmul(weights, basis)
        return ray / torch.linalg.vector_norm(ray)

    def broadcast_to_layers(
        self,
        target_layers: Sequence[int],
        *,
        source_layer: int | None = None,
    ) -> SubspaceBasis:
        """Broadcast a single validated layer basis across ``target_layers``.

        Useful for Arditi et al. (2024) permanent weight orthogonalization, where
        one best direction selected on a single layer is projected out across all
        (or a chosen window of) decoder layers.
        """
        layers = [int(layer) for layer in target_layers]
        if not layers:
            raise ValueError("target_layers must be non-empty.")

        if source_layer is None:
            if len(self.selected_layers) != 1:
                raise ValueError(
                    "source_layer must be specified when SubspaceBasis has more than "
                    f"one selected layer ({self.selected_layers})."
                )
            src = self.selected_layers[0]
        else:
            src = int(source_layer)

        basis = self.get_basis(src)
        metadata = dict(self.metadata)
        metadata["broadcast_source_layer"] = src
        return SubspaceBasis(
            basis_by_layer={layer: basis.clone() for layer in layers},
            selected_layers=layers,
            method=self.method,
            polarity_convention=self.polarity_convention,
            metadata=metadata,
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "basis_by_layer": {
                int(layer): tensor.detach().cpu()
                for layer, tensor in self.basis_by_layer.items()
            },
            "selected_layers": list(self.selected_layers),
            "method": self.method,
            "polarity_convention": self.polarity_convention,
            "metadata": dict(self.metadata),
        }
        torch.save(payload, target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> SubspaceBasis:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        return cls(
            basis_by_layer={int(k): v for k, v in payload["basis_by_layer"].items()},
            selected_layers=[int(layer) for layer in payload["selected_layers"]],
            method=str(payload["method"]),
            polarity_convention=str(payload["polarity_convention"]),
            metadata=dict(payload.get("metadata", {})),
        )


class SubspaceEstimator(Protocol):
    """Contract implemented by direction/cone estimators (dim, rdo, rco, wrdo)."""

    def estimate(
        self,
        positive_by_layer: dict[int, torch.Tensor],
        negative_by_layer: dict[int, torch.Tensor],
        **kwargs: Any,
    ) -> SubspaceBasis: ...


ESTIMATOR_REGISTRY: dict[str, type[Any]] = {}


def register_estimator(name: str):
    """Register an estimator class under a canonical method name."""

    def decorator(cls: type[Any]) -> type[Any]:
        ESTIMATOR_REGISTRY[name] = cls
        return cls

    return decorator


def get_estimator(name: str) -> type[Any]:
    if name not in ESTIMATOR_REGISTRY:
        available = ", ".join(sorted(ESTIMATOR_REGISTRY)) or "(none)"
        raise KeyError(f"Unknown estimator '{name}'. Registered estimators: {available}")
    return ESTIMATOR_REGISTRY[name]
