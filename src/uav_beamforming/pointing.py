"""Convert camera or IMU angle tracks into a beamforming pointing prior."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class PointingPrior:
    nominal_angle_deg: float
    jitter_sigma_deg: float
    uncertainty_half_width_deg: float
    effective_samples: int
    mean_confidence: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class PointingTrack:
    timestamps_s: np.ndarray
    angles_deg: np.ndarray
    confidences: np.ndarray

    @property
    def sample_count(self) -> int:
        return int(self.timestamps_s.size)


@dataclass(frozen=True)
class PointingWindow:
    start_s: float
    end_s: float
    center_s: float
    prior: PointingPrior

    def to_dict(self) -> dict[str, float | int]:
        return {
            "start_s": self.start_s,
            "end_s": self.end_s,
            "center_s": self.center_s,
            **self.prior.to_dict(),
        }


def estimate_pointing_prior(
    angles_deg: ArrayLike,
    *,
    confidences: ArrayLike | None = None,
    sigma_multiplier: float = 3.0,
    minimum_half_width_deg: float = 6.0,
) -> PointingPrior:
    """Estimate a confidence-weighted nominal direction and jitter scale."""
    angles = np.asarray(angles_deg, dtype=np.float64).reshape(-1)
    if angles.size < 2 or not np.all(np.isfinite(angles)):
        raise ValueError("at least two finite angle measurements are required")
    if sigma_multiplier <= 0 or minimum_half_width_deg <= 0:
        raise ValueError("uncertainty parameters must be positive")

    if confidences is None:
        weights = np.ones_like(angles)
    else:
        weights = np.asarray(confidences, dtype=np.float64).reshape(-1)
        if weights.shape != angles.shape:
            raise ValueError("confidences must match angles_deg")
        if not np.all(np.isfinite(weights)):
            raise ValueError("confidences must be finite")
        weights = np.clip(weights, 0.0, 1.0)
        if float(np.sum(weights)) <= 0:
            raise ValueError("at least one confidence must be positive")

    normalized = weights / np.sum(weights)
    nominal = float(np.sum(normalized * angles))
    variance = float(np.sum(normalized * (angles - nominal) ** 2))
    jitter_sigma = float(np.sqrt(max(variance, 0.0)))
    half_width = float(max(sigma_multiplier * jitter_sigma, minimum_half_width_deg))
    return PointingPrior(
        nominal_angle_deg=nominal,
        jitter_sigma_deg=jitter_sigma,
        uncertainty_half_width_deg=half_width,
        effective_samples=int(np.count_nonzero(weights)),
        mean_confidence=float(np.mean(weights)),
    )


def read_pointing_track(path: str | Path) -> PointingTrack:
    """Read and validate timestamp_s, angle_deg, confidence records."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"pointing track not found: {csv_path}")

    timestamps: list[float] = []
    angles: list[float] = []
    confidences: list[float] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"timestamp_s", "angle_deg", "confidence"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("CSV must contain timestamp_s, angle_deg, and confidence columns")
        for row in reader:
            timestamps.append(float(row["timestamp_s"]))
            angles.append(float(row["angle_deg"]))
            confidences.append(float(row["confidence"]))
    if len(timestamps) < 2:
        raise ValueError("pointing track must contain at least two observations")

    timestamp_array = np.asarray(timestamps, dtype=np.float64)
    angle_array = np.asarray(angles, dtype=np.float64)
    confidence_array = np.asarray(confidences, dtype=np.float64)
    if not (
        np.all(np.isfinite(timestamp_array))
        and np.all(np.isfinite(angle_array))
        and np.all(np.isfinite(confidence_array))
    ):
        raise ValueError("pointing track values must be finite")
    order = np.argsort(timestamp_array, kind="stable")
    timestamp_array = timestamp_array[order]
    angle_array = angle_array[order]
    confidence_array = np.clip(confidence_array[order], 0.0, 1.0)
    if timestamp_array[-1] <= timestamp_array[0]:
        raise ValueError("pointing track timestamps must span a positive duration")
    return PointingTrack(
        timestamps_s=timestamp_array,
        angles_deg=angle_array,
        confidences=confidence_array,
    )


def window_pointing_track(
    track: PointingTrack,
    *,
    window_duration_s: float = 0.5,
    minimum_samples: int = 2,
    sigma_multiplier: float = 3.0,
    minimum_half_width_deg: float = 6.0,
) -> list[PointingWindow]:
    """Split a track into fixed-duration windows and estimate one prior per window."""
    if window_duration_s <= 0:
        raise ValueError("window_duration_s must be positive")
    if minimum_samples < 2:
        raise ValueError("minimum_samples must be at least 2")
    start_time = float(track.timestamps_s[0])
    window_indices = np.floor((track.timestamps_s - start_time) / window_duration_s).astype(int)
    windows: list[PointingWindow] = []
    for index in np.unique(window_indices):
        mask = window_indices == index
        if int(np.count_nonzero(mask)) < minimum_samples:
            continue
        prior = estimate_pointing_prior(
            track.angles_deg[mask],
            confidences=track.confidences[mask],
            sigma_multiplier=sigma_multiplier,
            minimum_half_width_deg=minimum_half_width_deg,
        )
        window_start = start_time + float(index) * window_duration_s
        window_end = window_start + window_duration_s
        windows.append(
            PointingWindow(
                start_s=window_start,
                end_s=window_end,
                center_s=0.5 * (window_start + window_end),
                prior=prior,
            )
        )
    if not windows:
        raise ValueError(
            "no pointing window contains enough samples; increase duration or window size"
        )
    return windows


def read_pointing_csv(path: str | Path) -> PointingPrior:
    """Read a complete pointing track and estimate one global prior."""
    track = read_pointing_track(path)
    return estimate_pointing_prior(
        track.angles_deg,
        confidences=track.confidences,
    )
