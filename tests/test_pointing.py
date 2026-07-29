from pathlib import Path

import pytest

from uav_beamforming.pointing import (
    estimate_pointing_prior,
    read_pointing_csv,
    read_pointing_track,
    window_pointing_track,
)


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


def test_window_pointing_track(tmp_path: Path) -> None:
    path = tmp_path / "track.csv"
    path.write_text(
        "timestamp_s,angle_deg,confidence\n"
        "0.0,-10.0,1.0\n0.1,-8.0,1.0\n"
        "0.6,10.0,1.0\n0.7,12.0,1.0\n",
        encoding="utf-8",
    )
    track = read_pointing_track(path)
    windows = window_pointing_track(track, window_duration_s=0.5)
    assert len(windows) == 2
    assert windows[0].prior.nominal_angle_deg == pytest.approx(-9.0)
    assert windows[1].prior.nominal_angle_deg == pytest.approx(11.0)
