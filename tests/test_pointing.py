from pathlib import Path

import pytest

from uav_beamforming.pointing import estimate_pointing_prior, read_pointing_csv


def test_pointing_prior_uses_confidence_weights() -> None:
    prior = estimate_pointing_prior(
        [10.0, 11.0, 30.0],
        confidences=[1.0, 1.0, 0.0],
    )
    assert prior.nominal_angle_deg == pytest.approx(10.5)
    assert prior.jitter_sigma_deg == pytest.approx(0.5)
    assert prior.uncertainty_half_width_deg == 6.0
    assert prior.effective_samples == 2


def test_read_pointing_csv(tmp_path: Path) -> None:
    path = tmp_path / "track.csv"
    path.write_text(
        "timestamp_s,angle_deg,confidence\n0.0,9.0,0.8\n0.1,11.0,1.0\n",
        encoding="utf-8",
    )
    prior = read_pointing_csv(path)
    assert 9.0 < prior.nominal_angle_deg < 11.0
    assert prior.mean_confidence == pytest.approx(0.9)
