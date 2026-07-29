"""Narrowband Monte Carlo model from Eqs. (2), (3), and (6)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from uav_beamforming.array import steering_vector


@dataclass(frozen=True)
class SnapshotBatch:
    snapshots: NDArray[np.complex128]
    sample_covariance: NDArray[np.complex128]
    true_incm: NDArray[np.complex128]
    realized_soi_angle_deg: float
    soi_power: float
    noise_power: float
    interference_angles_deg: tuple[float, ...]
    interference_powers: tuple[float, ...]


def _complex_normal(
    rng: np.random.Generator,
    shape: tuple[int, ...],
) -> NDArray[np.complex128]:
    real = rng.standard_normal(shape)
    imag = rng.standard_normal(shape)
    return ((real + 1.0j * imag) / np.sqrt(2.0)).astype(np.complex128)


def generate_snapshots(
    *,
    rng: np.random.Generator,
    sensor_count: int = 16,
    spacing_wavelength: float = 0.5,
    nominal_angle_deg: float = 10.0,
    jitter_sigma_deg: float = 3.0,
    realized_soi_angle_deg: float | None = None,
    interference_angles_deg: tuple[float, ...] = (-30.0, 60.0),
    snr_db: float = 10.0,
    inr_db: float | tuple[float, ...] = 30.0,
    snapshots: int = 100,
    noise_power: float = 1.0,
) -> SnapshotBatch:
    """Generate one realization, holding the realized SOI direction over N snapshots."""
    if snapshots < 1:
        raise ValueError("snapshots must be positive")
    if noise_power <= 0:
        raise ValueError("noise_power must be positive")
    if jitter_sigma_deg < 0:
        raise ValueError("jitter_sigma_deg must be nonnegative")

    angles = tuple(float(angle) for angle in interference_angles_deg)
    if isinstance(inr_db, tuple):
        inr_values = tuple(float(value) for value in inr_db)
    else:
        inr_values = (float(inr_db),) * len(angles)
    if len(inr_values) != len(angles):
        raise ValueError("inr_db must have one value per interference angle")

    if realized_soi_angle_deg is None:
        realized_angle = float(nominal_angle_deg + rng.normal(0.0, jitter_sigma_deg))
    else:
        realized_angle = float(realized_soi_angle_deg)
    if not -90.0 <= realized_angle <= 90.0:
        raise ValueError("realized_soi_angle_deg must lie in [-90, 90]")
    soi_power = float(noise_power * 10.0 ** (snr_db / 10.0))
    interference_powers = tuple(float(noise_power * 10.0 ** (value / 10.0)) for value in inr_values)

    soi_vector = steering_vector(realized_angle, sensor_count, spacing_wavelength)
    soi_signal = np.sqrt(soi_power) * _complex_normal(rng, (snapshots,))
    data = soi_vector[:, None] * soi_signal[None, :]

    true_incm = noise_power * np.eye(sensor_count, dtype=np.complex128)
    for angle, power in zip(angles, interference_powers, strict=True):
        vector = steering_vector(angle, sensor_count, spacing_wavelength)
        waveform = np.sqrt(power) * _complex_normal(rng, (snapshots,))
        data = data + vector[:, None] * waveform[None, :]
        true_incm = true_incm + power * np.outer(vector, vector.conj())

    noise = np.sqrt(noise_power) * _complex_normal(rng, (sensor_count, snapshots))
    data = (data + noise).astype(np.complex128)
    sample_covariance = data @ data.conj().T / float(snapshots)
    sample_covariance = 0.5 * (sample_covariance + sample_covariance.conj().T)

    return SnapshotBatch(
        snapshots=data,
        sample_covariance=sample_covariance,
        true_incm=true_incm,
        realized_soi_angle_deg=realized_angle,
        soi_power=soi_power,
        noise_power=float(noise_power),
        interference_angles_deg=angles,
        interference_powers=interference_powers,
    )
