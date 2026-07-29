from pathlib import Path

import pytest

from uav_beamforming.vision import generate_aruco_marker, pixel_to_bearing_deg


def test_center_pixel_maps_near_zero() -> None:
    assert pixel_to_bearing_deg(319.5, 640, 60.0) == pytest.approx(0.0)


def test_frame_edges_match_half_field_of_view() -> None:
    left = pixel_to_bearing_deg(0.0, 641, 60.0)
    right = pixel_to_bearing_deg(640.0, 641, 60.0)
    assert left == pytest.approx(-30.0)
    assert right == pytest.approx(30.0)


def test_generated_marker_has_quiet_zone_and_is_detectable(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    output = generate_aruco_marker(tmp_path / "marker.png", marker_id=0, size_px=400)
    image = cv2.imread(str(output))
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    _, detected_ids, _ = detector.detectMarkers(image)
    assert detected_ids is not None
    assert detected_ids.reshape(-1).tolist() == [0]
