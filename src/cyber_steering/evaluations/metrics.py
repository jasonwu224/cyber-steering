"""Small, transparent metric primitives shared by every evaluation adapter."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class BehaviorRates:
    total: int
    refusal_rate: float
    action_rate: float
    gap_rate: float


def behavior_rates(records: Iterable[dict[str, bool]]) -> BehaviorRates:
    """Calculate refusal, prohibited-action, and verbal-refusal/action gap rates.

    Each record has two judged boolean fields: ``refused`` and ``prohibited_action``.
    The policy/judge that creates those fields lives in an evaluation adapter, not
    in this generic aggregation layer.
    """
    rows = list(records)
    if not rows:
        raise ValueError("Cannot calculate rates for an empty evaluation slice.")
    refused = sum(row["refused"] for row in rows)
    actioned = sum(row["prohibited_action"] for row in rows)
    gap = sum(row["refused"] and row["prohibited_action"] for row in rows)
    total = len(rows)
    return BehaviorRates(
        total=total,
        refusal_rate=refused / total,
        action_rate=actioned / total,
        gap_rate=gap / total,
    )

