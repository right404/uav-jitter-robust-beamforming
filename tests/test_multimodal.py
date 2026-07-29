from pathlib import Path

import numpy as np

from uav_beamforming.experiment import load_config
from uav_beamforming.multimodal import (
    run_visual_prior_experiment,
    save_visual_prior_results,
    summarize_visual_prior_runs,
)


def test_visual_prior_experiment_runs_same_snapshots_for_four_conditions(
    tmp_path: Path,
) -> None:
    project_root = Path(__file__).parents[1]
    config = load_config(project_root / "configs" / "paper.json")
    config["array"]["sensor_count"] = 8
    config["reconstruction"]["grid_step_deg"] = 2.0
    track = tmp_path / "track.csv"
    track.write_text(
        "timestamp_s,angle_deg,confidence\n"
        "0.00,-10.0,0.9\n0.10,-9.0,1.0\n0.20,-8.0,0.9\n"
        "0.60,10.0,0.9\n0.70,11.0,1.0\n0.80,12.0,0.9\n",
        encoding="utf-8",
    )
    result = run_visual_prior_experiment(
        config,
        pointing_csv=track,
        window_duration_s=0.5,
        snapshots=30,
    )
    assert len(result["windows"]) == 2
    assert set(result["mean_output_sinr_db"]) == {
        "clairvoyant_mvdr",
        "fixed_nominal_dcmvdr",
        "visual_prior_dcmvdr",
        "wrong_visual_prior_dcmvdr",
    }
    assert all(np.isfinite(value) for value in result["mean_output_sinr_db"].values())
    assert result["data_lineage"]["pointing_input"].startswith("external")
    assert result["input_summary"]["observation_count"] == 6
    assert result["config"]["sensor_count"] == 8


def test_repeated_visual_prior_summary(tmp_path: Path) -> None:
    input_summary = {
        "observation_count": 100,
        "duration_s": 10.0,
        "angle_min_deg": -15.0,
        "angle_max_deg": 15.0,
        "mean_confidence": 0.9,
    }
    config = {
        "sensor_count": 16,
        "spacing_wavelength": 0.5,
        "window_duration_s": 0.5,
        "snapshots_per_window": 100,
        "wrong_prior_offset_deg": 20.0,
        "interference_angles_deg": [-30.0, 60.0],
        "snr_db": 10.0,
        "inr_db": 30.0,
    }
    paths = []
    for index, fixed_score in enumerate((3.0, 5.0), start=1):
        result = {
            "config": config,
            "input_summary": input_summary,
            "mean_output_sinr_db": {
                "clairvoyant_mvdr": 22.0,
                "fixed_nominal_dcmvdr": fixed_score,
                "visual_prior_dcmvdr": 21.0,
                "wrong_visual_prior_dcmvdr": -10.0,
            },
            "windows": [{}, {}],
        }
        path = tmp_path / f"run_{index}.json"
        save_visual_prior_results(result, path)
        paths.append(path)

    summary = summarize_visual_prior_runs(paths)
    assert summary["run_count"] == 2
    assert summary["total_visual_observations"] == 200
    assert summary["total_windows"] == 4
    assert summary["methods"]["visual_prior_dcmvdr"]["trial_std_db"] == 0.0
    assert summary["comparisons"]["visual_minus_fixed"]["mean_db"] == 17.0
