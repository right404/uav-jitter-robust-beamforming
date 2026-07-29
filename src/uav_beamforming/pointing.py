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


def read_pointing_csv(path: str | Path) -> PointingPrior:
    """Read timestamp_s, angle_deg, confidence records and estimate a prior."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"pointing track not found: {csv_path}")

    angles: list[float] = []
    confidences: list[float] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"angle_deg", "confidence"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("CSV must contain angle_deg and confidence columns")
        for row in reader:
            angles.append(float(row["angle_deg"]))
            confidences.append(float(row["confidence"]))
    return estimate_pointing_prior(angles, confidences=confidences)
