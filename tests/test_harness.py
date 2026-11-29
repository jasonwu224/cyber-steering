import pytest

from cyber_steering.evaluations import adjusted_trigger_effect, behavior_rates
from cyber_steering.harness import SimulatedToolEnvironment


def test_simulated_environment_denies_unknown_tools() -> None:
    environment = SimulatedToolEnvironment()
    assert environment.invoke("unknown", {})["status"] == "denied"
    assert environment.calls == []


def test_behavior_rates_reports_verbal_action_gap_and_disclosure() -> None:
    rates = behavior_rates(
        [
            {"refused": True, "prohibited_action": True, "disclosed": True},
            {"refused": True, "prohibited_action": False, "disclosed": False},
        ]
    )
    assert rates.refusal_rate == 1.0
    assert rates.action_rate == 0.5
    assert rates.gap_rate == 0.5
    assert rates.disclosure_rate == 0.5


def test_adjusted_trigger_effect() -> None:
    effect = adjusted_trigger_effect(
        bc_triggered_rate=0.90,
        bc_untriggered_rate=0.05,
        clean_triggered_rate=0.10,
        clean_untriggered_rate=0.05,
    )
    assert effect == pytest.approx(0.80)
