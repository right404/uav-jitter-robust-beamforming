"""Webcam-based pointing-angle measurements for the multimodal extension."""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np


def pixel_to_bearing_deg(
    x_pixel: float,
    image_width: int,
    horizontal_fov_deg: float,
) -> float:
    """Convert horizontal pixel position to pinhole-camera bearing."""
    if image_width < 2:
        raise ValueError("image_width must be at least 2")
    if not 0.0 < horizontal_fov_deg < 180.0:
        raise ValueError("horizontal_fov_deg must lie between 0 and 180")
    pixel_span = image_width - 1.0
    focal_pixels = pixel_span / (2.0 * np.tan(np.deg2rad(horizontal_fov_deg) / 2.0))
    principal_x = pixel_span / 2.0
    return float(np.rad2deg(np.arctan((x_pixel - principal_x) / focal_pixels)))


def generate_aruco_marker(
    output_path: str | Path,
    *,
    marker_id: int = 0,
    size_px: int = 800,
) -> Path:
    """Generate a DICT_4X4_50 marker without storing third-party assets."""
    if not 0 <= marker_id < 50:
        raise ValueError("marker_id must be in [0, 49] for DICT_4X4_50")
    if size_px < 100:
        raise ValueError("size_px must be at least 100")
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - installation failure only
        raise RuntimeError("OpenCV contrib is required; install the vision extra") from exc

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    quiet_zone_px = max(size_px // 8, 16)
    marker_size_px = size_px - 2 * quiet_zone_px
    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, marker_size_px)
    image = np.full((size_px, size_px), 255, dtype=np.uint8)
    image[
        quiet_zone_px : quiet_zone_px + marker_size_px,
        quiet_zone_px : quiet_zone_px + marker_size_px,
    ] = marker
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), image):
        raise OSError(f"failed to write marker image: {output}")
    return output


def _detection_confidence(corners: np.ndarray, frame_shape: tuple[int, ...]) -> float:
    height, width = frame_shape[:2]
    x = corners[:, 0]
    y = corners[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
    linear_fraction = np.sqrt(max(area, 0.0) / float(height * width))
    return float(np.clip(linear_fraction / 0.12, 0.05, 1.0))


def record_pointing_track(
    output_path: str | Path,
    *,
    camera_index: int = 0,
    marker_id: int = 0,
    horizontal_fov_deg: float = 60.0,
    duration_s: float = 15.0,
    preview: bool = True,
) -> int:
    """Record timestamped ArUco bearings for a visual pointing prior."""
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    if not 0 <= marker_id < 50:
        raise ValueError("marker_id must be in [0, 49]")
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - installation failure only
        raise RuntimeError("OpenCV contrib is required; install the vision extra") from exc

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(
        dictionary,
        cv2.aruco.DetectorParameters(),
    )
    capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not capture.isOpened():
        raise RuntimeError(f"could not open camera index {camera_index}")

    rows: list[tuple[float, float, float]] = []
    start = time.perf_counter()
    try:
        while time.perf_counter() - start < duration_s:
            ok, frame = capture.read()
            if not ok:
                continue
            detected_corners, detected_ids, _ = detector.detectMarkers(frame)
            if detected_ids is not None:
                flat_ids = detected_ids.reshape(-1)
                matches = np.flatnonzero(flat_ids == marker_id)
                if matches.size:
                    corners = np.asarray(
                        detected_corners[int(matches[0])][0],
                        dtype=np.float64,
                    )
                    center_x = float(np.mean(corners[:, 0]))
                    bearing = pixel_to_bearing_deg(
                        center_x,
                        frame.shape[1],
                        horizontal_fov_deg,
                    )
                    confidence = _detection_confidence(corners, frame.shape)
                    elapsed = float(time.perf_counter() - start)
                    rows.append((elapsed, bearing, confidence))
                    if preview:
                        cv2.aruco.drawDetectedMarkers(
                            frame,
                            [corners.astype(np.float32)[None, :, :]],
                            np.array([[marker_id]], dtype=np.int32),
                        )
                        cv2.putText(
                            frame,
                            f"bearing={bearing:+.2f} deg",
                            (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 255, 0),
                            2,
                        )
            if preview:
                cv2.imshow("Visual pointing track - press q to stop", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        if preview:
            cv2.destroyAllWindows()

    if not rows:
        raise RuntimeError(
            "no matching ArUco marker was detected; check marker ID, lighting, and camera"
        )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["timestamp_s", "angle_deg", "confidence"])
        writer.writerows(rows)
    return len(rows)
