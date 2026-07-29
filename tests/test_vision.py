import pytest

from uav_beamforming.vision import pixel_to_bearing_deg


def test_center_pixel_maps_near_zero() -> None:
    assert pixel_to_bearing_deg(319.5, 640, 60.0) == pytest.approx(0.0)


def test_frame_edges_match_half_field_of_view() -> None:
    left = pixel_to_bearing_deg(0.0, 641, 60.0)
    right = pixel_to_bearing_deg(640.0, 641, 60.0)
    assert left == pytest.approx(-30.0)
    assert right == pytest.approx(30.0)
