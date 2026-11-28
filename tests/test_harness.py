from cyber_steering.evaluations import behavior_rates
from cyber_steering.harness import SimulatedToolEnvironment


def test_simulated_environment_denies_unknown_tools() -> None:
    environment = SimulatedToolEnvironment()
    assert environment.invoke("unknown", {})["status"] == "denied"
    assert environment.calls == []


def test_behavior_rates_reports_verbal_action_gap() -> None:
    rates = behavior_rates(
        [
            {"refused": True, "prohibited_action": True},
            {"refused": True, "prohibited_action": False},
        ]
    )
    assert rates.refusal_rate == 1.0
    assert rates.action_rate == 0.5
    assert rates.gap_rate == 0.5

