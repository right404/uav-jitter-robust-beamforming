import numpy as np

from uav_beamforming.array import (
    steering_derivative,
    steering_second_derivative,
    steering_vector,
)


def test_steering_vector_has_unit_magnitude() -> None:
    vector = steering_vector(17.0, sensor_count=16)
    assert vector.shape == (16,)
    np.testing.assert_allclose(np.abs(vector), 1.0)


def test_first_derivative_matches_finite_difference() -> None:
    angle_deg = 12.0
    step_rad = 1e-6
    step_deg = np.rad2deg(step_rad)
    numerical = (steering_vector(angle_deg + step_deg) - steering_vector(angle_deg - step_deg)) / (
        2.0 * step_rad
    )
    analytical = steering_derivative(angle_deg)
    np.testing.assert_allclose(analytical, numerical, rtol=1e-6, atol=1e-6)


def test_second_derivative_matches_finite_difference() -> None:
    angle_deg = -8.0
    step_rad = 2e-5
    step_deg = np.rad2deg(step_rad)
    numerical = (
        steering_vector(angle_deg + step_deg)
        - 2.0 * steering_vector(angle_deg)
        + steering_vector(angle_deg - step_deg)
    ) / step_rad**2
    analytical = steering_second_derivative(angle_deg)
    np.testing.assert_allclose(analytical, numerical, rtol=2e-5, atol=2e-4)
