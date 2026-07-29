import json
from pathlib import Path

from uav_beamforming.validation import verify_saved_results


def test_verify_saved_results(tmp_path: Path) -> None:
    config = {"optimization": {"derivative_bound": 20.0}}
    calibration = {
        "selected_derivative_bound": 20.0,
        "distance_from_best_db": 0.2,
    }
    lengths = {
        "snr_sweep": 9,
        "jitter_sweep": 6,
        "snapshot_sweep": 6,
        "interferer_count_sweep": 4,
        "inr_sweep": 4,
    }
    scenarios = {}
    for name, length in lengths.items():
        x_values = list(range(length))
        if name == "snr_sweep":
            x_values = [-10, -5, 0, 5, 10, 15, 20, 25, 30]
        scenarios[name] = {
            "x": x_values,
            "clairvoyant_mvdr": [22.0] * length,
            "sample_mvdr_nominal": [5.0] * length,
            "self_centered_dcmvdr": [20.0] * length,
        }
    results = {
        "paper": {"doi": "10.1109/LSP.2026.3692443"},
        "quick_mode": False,
        "config": config,
        "scenarios": scenarios,
    }

    paths = {}
    for name, value in (
        ("config", config),
        ("calibration", calibration),
        ("results", results),
    ):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        paths[name] = path

    summary = verify_saved_results(
        config_path=paths["config"],
        calibration_path=paths["calibration"],
        results_path=paths["results"],
    )
    assert summary["derivative_bound"] == 20.0
    assert summary["default_output_sinr_db"] == 20.0
