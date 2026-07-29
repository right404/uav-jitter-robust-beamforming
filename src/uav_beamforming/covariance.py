"""Self-centered Capon-spectrum INCM reconstruction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from uav_beamforming.array import steering_matrix


@dataclass(frozen=True)
class ReconstructionResult:
    incm: NDArray[np.complex128]
    angles_deg: NDArray[np.float64]
    capon_spectrum: NDArray[np.float64]
    interference_spectrum: NDArray[np.float64]
    local_peak_angle_deg: float
    center_angle_deg: float
    exclusion_half_width_deg: float
    capon_loading: float


def regularized_capon_spectrum(
    sample_covariance: NDArray[np.complex128],
    angles_deg: ArrayLike,
    *,
    spacing_wavelength: float = 0.5,
    loading_fraction: float = 0.01,
) -> tuple[NDArray[np.float64], float]:
    """Evaluate Eq. (10) on an angular grid."""
    covariance = np.asarray(sample_covariance, dtype=np.complex128)
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        raise ValueError("sample_covariance must be square")
    if loading_fraction <= 0:
        raise ValueError("loading_fraction must be positive")

    sensor_count = covariance.shape[0]
    angles = np.asarray(angles_deg, dtype=np.float64).reshape(-1)
    dictionary = steering_matrix(angles, sensor_count, spacing_wavelength)
    loading = float(loading_fraction * np.real(np.trace(covariance)) / float(sensor_count))
    regularized = covariance + loading * np.eye(sensor_count, dtype=np.complex128)
    actions = np.linalg.solve(regularized, dictionary)
    denominators = np.real(np.sum(dictionary.conj() * actions, axis=0))
    spectrum = 1.0 / np.maximum(denominators, np.finfo(np.float64).eps)
    return spectrum.astype(np.float64), loading


def estimate_self_center(
    sample_covariance: NDArray[np.complex128],
    *,
    nominal_angle_deg: float,
    exclusion_half_width_deg: float,
    local_scan_half_width_deg: float = 8.0,
    gate_fraction: float = 0.3,
    grid_step_deg: float = 0.5,
    spacing_wavelength: float = 0.5,
    loading_fraction: float = 0.01,
) -> tuple[float, float]:
    """Apply Eqs. (7) and (11) to obtain the local peak and gated center."""
    if exclusion_half_width_deg <= 0:
        raise ValueError("exclusion_half_width_deg must be positive")
    if local_scan_half_width_deg <= 0 or grid_step_deg <= 0:
        raise ValueError("scan widths and grid step must be positive")

    start = max(-90.0, nominal_angle_deg - local_scan_half_width_deg)
    stop = min(90.0, nominal_angle_deg + local_scan_half_width_deg)
    angles = np.arange(start, stop + 0.5 * grid_step_deg, grid_step_deg)
    spectrum, _ = regularized_capon_spectrum(
        sample_covariance,
        angles,
        spacing_wavelength=spacing_wavelength,
        loading_fraction=loading_fraction,
    )
    peak = float(angles[int(np.argmax(spectrum))])
    threshold = float(gate_fraction * exclusion_half_width_deg)
    center = peak if abs(peak - nominal_angle_deg) > threshold else float(nominal_angle_deg)
    return peak, center


def _trapezoid_weights(size: int, step: float) -> NDArray[np.float64]:
    weights = np.full(size, step, dtype=np.float64)
    if size > 1:
        weights[0] *= 0.5
        weights[-1] *= 0.5
    return weights


def reconstruct_self_centered_incm(
    sample_covariance: NDArray[np.complex128],
    *,
    noise_power: float,
    nominal_angle_deg: float,
    jitter_sigma_deg: float,
    spacing_wavelength: float = 0.5,
    field_of_view_deg: tuple[float, float] = (-90.0, 90.0),
    grid_step_deg: float = 0.5,
    local_scan_half_width_deg: float = 8.0,
    minimum_exclusion_half_width_deg: float = 6.0,
    jitter_sigma_multiplier: float = 3.0,
    gate_fraction: float = 0.3,
    loading_fraction: float = 0.01,
) -> ReconstructionResult:
    """Reconstruct Eqs. (12) and (13) outside the self-centered target sector."""
    if noise_power <= 0:
        raise ValueError("noise_power must be positive")
    if jitter_sigma_deg < 0:
        raise ValueError("jitter_sigma_deg must be nonnegative")
    start, stop = map(float, field_of_view_deg)
    if start >= stop or grid_step_deg <= 0:
        raise ValueError("invalid field_of_view_deg or grid_step_deg")

    exclusion_half_width = max(
        jitter_sigma_multiplier * jitter_sigma_deg,
        minimum_exclusion_half_width_deg,
    )
    peak, center = estimate_self_center(
        sample_covariance,
        nominal_angle_deg=nominal_angle_deg,
        exclusion_half_width_deg=exclusion_half_width,
        local_scan_half_width_deg=local_scan_half_width_deg,
        gate_fraction=gate_fraction,
        grid_step_deg=grid_step_deg,
        spacing_wavelength=spacing_wavelength,
        loading_fraction=loading_fraction,
    )

    angles = np.arange(start, stop + 0.5 * grid_step_deg, grid_step_deg)
    capon, loading = regularized_capon_spectrum(
        sample_covariance,
        angles,
        spacing_wavelength=spacing_wavelength,
        loading_fraction=loading_fraction,
    )
    interference = np.maximum(capon - noise_power, 0.0)
    target_mask = np.abs(angles - center) <= exclusion_half_width
    interference = interference.copy()
    interference[target_mask] = 0.0

    sensor_count = sample_covariance.shape[0]
    dictionary = steering_matrix(angles, sensor_count, spacing_wavelength)
    # The sampled spectrum is treated as a density per degree on the paper's
    # 0.5-degree grid. Steering derivatives remain with respect to radians.
    weights = _trapezoid_weights(angles.size, grid_step_deg)
    weighted_dictionary = dictionary * (interference * weights)[None, :]
    incm = weighted_dictionary @ dictionary.conj().T
    incm = incm + noise_power * np.eye(sensor_count, dtype=np.complex128)
    incm = 0.5 * (incm + incm.conj().T)

    return ReconstructionResult(
        incm=incm,
        angles_deg=angles,
        capon_spectrum=capon,
        interference_spectrum=interference,
        local_peak_angle_deg=peak,
        center_angle_deg=center,
        exclusion_half_width_deg=float(exclusion_half_width),
        capon_loading=loading,
    )
