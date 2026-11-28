from pathlib import Path

from cyber_steering.config import load_experiment


def test_pilot_config_loads() -> None:
    root = Path(__file__).parents[1]
    config = load_experiment(root / "configs/experiments/pilot_dim.yaml")
    assert config.intervention.method == "dim"
    assert config.sequence == "ab"

