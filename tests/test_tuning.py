import json
from pathlib import Path

from uav_beamforming.experiment import load_config, tune_derivative_bound


def test_tuning_selects_smallest_near_optimal_candidate() -> None:
    config_path = Path(__file__).parents[1] / "configs" / "paper.json"
    config = load_config(config_path)
    result = tune_derivative_bound(
        config,
        candidates=(10.0, 20.0, 30.0),
        trials_per_condition=1,
        tolerance_db=100.0,
    )
    assert result["selected_derivative_bound"] == 10.0
    assert len(result["candidates"]) == 3
    json.dumps(result)
