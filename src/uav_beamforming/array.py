"""Uniform-linear-array manifold and angular derivatives."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _sensor_indices(sensor_count: int) -> NDArray[np.float64]:
    if sensor_count < 2:
        raise ValueError("sensor_count must be at least 2")
    return np.arange(sensor_count, dtype=np.float64)


def steering_vector(
    angle_deg: float,
    sensor_count: int = 16,
    spacing_wavelength: float = 0.5,
) -> NDArray[np.complex128]:
    """Return Eq. (1), using angle in degrees and wavelength-normalized spacing."""
    if spacing_wavelength <= 0:
        raise ValueError("spacing_wavelength must be positive")
    theta = np.deg2rad(float(angle_deg))
    indices = _sensor_indices(sensor_count)
    phase = -2.0j * np.pi * spacing_wavelength * indices * np.sin(theta)
    return np.exp(phase).astype(np.complex128)


def steering_matrix(
    angles_deg: ArrayLike,
    sensor_count: int = 16,
    spacing_wavelength: float = 0.5,
) -> NDArray[np.complex128]:
    """Stack steering vectors into an M-by-G angular dictionary."""
    angles = np.asarray(angles_deg, dtype=np.float64).reshape(-1)
    if angles.size == 0:
        raise ValueError("angles_deg must not be empty")
    return np.column_stack(
        [steering_vector(angle, sensor_count, spacing_wavelength) for angle in angles.tolist()]
    )


def steering_derivative(
    angle_deg: float,
    sensor_count: int = 16,
    spacing_wavelength: float = 0.5,
) -> NDArray[np.complex128]:
    """Return Eq. (15), the derivative with respect to angle in radians."""
    theta = np.deg2rad(float(angle_deg))
    indices = _sensor_indices(sensor_count)
    vector = steering_vector(angle_deg, sensor_count, spacing_wavelength)
    scale = -2.0j * np.pi * spacing_wavelength * np.cos(theta)
    return (scale * indices * vector).astype(np.complex128)


def steering_second_derivative(
    angle_deg: float,
    sensor_count: int = 16,
    spacing_wavelength: float = 0.5,
) -> NDArray[np.complex128]:
    """Return Eq. (16), the second derivative with respect to radians."""
    theta = np.deg2rad(float(angle_deg))
    indices = _sensor_indices(sensor_count)
    vector = steering_vector(angle_deg, sensor_count, spacing_wavelength)
    spatial_scale = 2.0 * np.pi * spacing_wavelength
    first_term = 1.0j * spatial_scale * np.sin(theta) * indices * vector
    second_term = spatial_scale**2 * np.cos(theta) ** 2 * indices**2 * vector
    return (first_term - second_term).astype(np.complex128)
