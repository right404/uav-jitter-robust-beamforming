import numpy as np

from uav_beamforming.array import steering_derivative, steering_vector
from uav_beamforming.beamformers import (
    derivative_constrained_mvdr,
    mvdr_weights,
)


def test_closed_form_mvdr_is_distortionless() -> None:
    covariance = np.diag(np.linspace(1.0, 2.0, 8)).astype(np.complex128)
    target = steering_vector(10.0, sensor_count=8)
    weights = mvdr_weights(covariance, target)
    np.testing.assert_allclose(np.vdot(weights, target), 1.0, atol=1e-10)


def test_derivative_constrained_mvdr_respects_constraints() -> None:
    covariance = np.eye(8, dtype=np.complex128)
    result = derivative_constrained_mvdr(
        covariance,
        center_angle_deg=10.0,
        derivative_bound=0.2,
        weight_norm_bound=5.0,
    )
    target = steering_vector(10.0, sensor_count=8)
    derivative = steering_derivative(10.0, sensor_count=8)
    assert abs(np.vdot(result.weights, target) - 1.0) <= 1e-5
    assert abs(np.vdot(result.weights, derivative)) <= 0.2 + 1e-5
    assert np.linalg.norm(result.weights) <= 5.0 + 1e-5
