"""Internal-consistency checks for committed experiment artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _read_json(path: str | Path) -> dict[str, Any]:
    json_path = Path(path)
    if not json_path.exists():
        raise FileNotFoundError(f"result artifact not found: {json_path}")
    with json_path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def verify_saved_results(
    *,
    config_path: str | Path,
    results_path: str | Path,
    calibration_path: str | Path,
) -> dict[str, Any]:
    """Check parameter lineage, scenario shapes, finiteness, and headline values."""
    config = _read_json(config_path)
    results = _read_json(results_path)
    calibration = _read_json(calibration_path)

    configured_delta = float(config["optimization"]["derivative_bound"])
    saved_delta = float(results["config"]["optimization"]["derivative_bound"])
    selected_delta = float(calibration["selected_derivative_bound"])
    if not np.isclose(configured_delta, saved_delta):
        raise ValueError("saved result derivative bound differs from current config")
    if not np.isclose(configured_delta, selected_delta):
        raise ValueError("configured derivative bound differs from calibration selection")
    if bool(results["quick_mode"]):
        raise ValueError("committed paper result must be a full run, not quick mode")

    scenario_lengths = {
        "snr_sweep": 9,
        "jitter_sweep": 6,
        "snapshot_sweep": 6,
        "interferer_count_sweep": 4,
        "inr_sweep": 4,
    }
    for name, expected_length in scenario_lengths.items():
        scenario = results["scenarios"][name]
        if len(scenario["x"]) != expected_length:
            raise ValueError(f"{name} has unexpected x-axis length")
        for method in (
            "clairvoyant_mvdr",
            "sample_mvdr_nominal",
            "self_centered_dcmvdr",
        ):
            values = np.asarray(scenario[method], dtype=np.float64)
            if values.shape != (expected_length,) or not np.all(np.isfinite(values)):
                raise ValueError(f"{name}/{method} is missing or non-finite")

    snr = results["scenarios"]["snr_sweep"]
    default_index = snr["x"].index(10.0)
    jitter = results["scenarios"]["jitter_sweep"]
    summary = {
        "doi": results["paper"]["doi"],
        "derivative_bound": configured_delta,
        "calibration_distance_from_best_db": float(calibration["distance_from_best_db"]),
        "default_output_sinr_db": float(snr["self_centered_dcmvdr"][default_index]),
        "jitter_1_to_6_deg_output_sinr_db": [
            float(max(jitter["self_centered_dcmvdr"])),
            float(min(jitter["self_centered_dcmvdr"])),
        ],
        "verified_scenarios": list(scenario_lengths),
    }
    return summary
