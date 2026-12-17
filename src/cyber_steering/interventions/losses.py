"""Appendix B, Equations 5–8, evaluated on supplied tensors.

An example consists of the [tokens, vocabulary] logits and its matching labels
or reference logits. Each example has equal weight, even for unequal lengths.
"""

from collections.abc import Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as F

Pair = tuple[torch.Tensor, torch.Tensor]


class Losses(NamedTuple):
    ablation: torch.Tensor
    addition: torch.Tensor
    retain: torch.Tensor

    @property
    def total(self):
        return self.ablation + self.addition + self.retain


def _mean_ce(examples: Sequence[Pair]) -> torch.Tensor:
    if not examples:
        raise ValueError("Missing CE examples")
    losses = []
    for logits, target in examples:
        if logits.ndim != 2 or not len(logits) or target.shape != logits.shape[:1]:
            raise ValueError("Expected one label per token")
        losses.append(F.cross_entropy(logits.float(), target))
    return torch.stack(losses).mean()


def retain_loss(examples: Sequence[Pair]) -> torch.Tensor:
    """Pairs are (edited logits, original logits). Compute KL(original || edited)."""
    if not examples:
        raise ValueError("Missing retain examples")
    losses = []
    for s, t in examples:
        if s.ndim != 2 or not len(s) or s.shape != t.shape:
            raise ValueError("Expected matching token and vocabulary axes")
        losses.append(
            F.kl_div(
                F.log_softmax(s.float(), dim=-1),
                F.softmax(t.detach().float(), dim=-1),
                reduction="batchmean",
            )
        )
    return torch.stack(losses).mean()


def rdo_losses(
    ablation: Sequence[Pair], addition: Sequence[Pair], retain: Sequence[Pair]
) -> Losses:
    return Losses(_mean_ce(ablation), _mean_ce(addition), retain_loss(retain))
