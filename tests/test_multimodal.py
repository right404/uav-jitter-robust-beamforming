from pathlib import Path

import numpy as np

from uav_beamforming.experiment import load_config
from uav_beamforming.multimodal import run_visual_prior_experiment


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
