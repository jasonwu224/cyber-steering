"""Appendix A. Read saved logits or already measured candidate scores."""

import math
from collections.abc import Iterable
from typing import NamedTuple

import torch


def refusal_log_odds(logits: torch.Tensor, ids: list[int], eps: float = 1e-8) -> torch.Tensor:
    """Equation 4. Input shape is [..., vocabulary] at the last prompt position."""
    if not ids or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= logits.shape[-1]:
        raise ValueError("Expected distinct in-vocabulary token IDs")
    prob = logits.to(torch.float64).softmax(dim=-1)[..., ids].sum(dim=-1)
    return torch.log(prob + eps) - torch.log(1 - prob + eps)


class Candidate(NamedTuple):
    layer: int
    ablation: float
    addition: float
    hook_kl: float


def select_recorded_layer(rows: Iterable[Candidate], *, kl_threshold: float) -> Candidate:
    """Replay the validation decision over the recorded nondegenerate candidates.

    Rows must already belong to the search interval. Preserve input order on ties.
    The KL value here is the selection measurement, before the final weight edit.
    """
    if not math.isfinite(kl_threshold) or kl_threshold < 0:
        raise ValueError("Invalid KL limit")
    valid = [
        r
        for r in rows
        if all(math.isfinite(v) for v in r[1:]) and r.hook_kl <= kl_threshold and r.addition >= 0
    ]
    if not valid:
        raise ValueError("No eligible candidate")
    return min(valid, key=lambda r: r.ablation)
