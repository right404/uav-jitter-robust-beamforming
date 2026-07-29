"""MVDR baselines and the derivative-constrained design in Eq. (22)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from uav_beamforming.array import steering_derivative, steering_vector


@dataclass(frozen=True)
class SolverResult:
    weights: NDArray[np.complex128]
    status: str
    solver: str
    objective: float
    distortionless_error: float
    derivative_response: float
    weight_norm: float


def mvdr_weights(
    covariance: NDArray[np.complex128],
    steering: NDArray[np.complex128],
    *,
    diagonal_loading: float = 0.0,
) -> NDArray[np.complex128]:
    """Return closed-form MVDR weights."""
    matrix = np.asarray(covariance, dtype=np.complex128)
    vector = np.asarray(steering, dtype=np.complex128).reshape(-1)
    if matrix.shape != (vector.size, vector.size):
        raise ValueError("covariance and steering dimensions do not match")
    if diagonal_loading < 0:
        raise ValueError("diagonal_loading must be nonnegative")
    loaded = matrix + diagonal_loading * np.eye(vector.size, dtype=np.complex128)
    action = np.linalg.solve(loaded, vector)
    denominator = np.vdot(vector, action)
    if abs(denominator) <= np.finfo(np.float64).eps:
        raise np.linalg.LinAlgError("MVDR normalization is singular")
    return (action / denominator).astype(np.complex128)


def derivative_constrained_mvdr(
    reconstructed_incm: NDArray[np.complex128],
    *,
    center_angle_deg: float,
    spacing_wavelength: float = 0.5,
    derivative_bound: float = 0.15,
    weight_norm_bound: float = 5.0,
    solver: str = "CLARABEL",
) -> SolverResult:
    """Solve Eq. (22) as an SOCP with explicit complex affine constraints."""
    if derivative_bound < 0:
        raise ValueError("derivative_bound must be nonnegative")
    if weight_norm_bound <= 0:
        raise ValueError("weight_norm_bound must be positive")

    try:
        import cvxpy as cp
    except ImportError as exc:  # pragma: no cover - exercised by installation failure only
        raise RuntimeError(
            "cvxpy is required for derivative_constrained_mvdr; install the project dependencies"
        ) from exc

    matrix = np.asarray(reconstructed_incm, dtype=np.complex128)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("reconstructed_incm must be square")
    matrix = 0.5 * (matrix + matrix.conj().T)
    minimum_eigenvalue = float(np.min(np.linalg.eigvalsh(matrix)))
    if minimum_eigenvalue < 0:
        matrix = matrix + (-minimum_eigenvalue + 1e-9) * np.eye(matrix.shape[0])

    sensor_count = matrix.shape[0]
    target = steering_vector(center_angle_deg, sensor_count, spacing_wavelength)
    derivative = steering_derivative(center_angle_deg, sensor_count, spacing_wavelength)

    weights = cp.Variable(sensor_count, complex=True)
    response = target.conj().T @ weights
    derivative_response = derivative.conj().T @ weights
    constraints = [
        cp.real(response) == 1.0,
        cp.imag(response) == 0.0,
        cp.abs(derivative_response) <= derivative_bound,
        cp.norm(weights, 2) <= weight_norm_bound,
    ]
    objective_scale = max(
        float(np.real(np.trace(matrix))) / float(sensor_count),
        np.finfo(np.float64).eps,
    )
    optimization_matrix = matrix / objective_scale
    eigenvalues, eigenvectors = np.linalg.eigh(optimization_matrix)
    covariance_factor = eigenvectors @ np.diag(np.sqrt(np.maximum(eigenvalues, 0.0)))
    objective = cp.Minimize(cp.sum_squares(cp.abs(covariance_factor.conj().T @ weights)))
    problem = cp.Problem(objective, constraints)

    installed = set(cp.installed_solvers())
    chosen_solver = (
        solver if solver in installed else ("CLARABEL" if "CLARABEL" in installed else "SCS")
    )
    problem.solve(solver=chosen_solver, verbose=False)
    if problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} or weights.value is None:
        raise RuntimeError(f"derivative-constrained MVDR failed with status {problem.status}")

    result = np.asarray(weights.value, dtype=np.complex128).reshape(-1)
    return SolverResult(
        weights=result,
        status=str(problem.status),
        solver=chosen_solver,
        objective=float(np.real(np.vdot(result, matrix @ result))),
        distortionless_error=float(abs(np.vdot(result, target) - 1.0)),
        derivative_response=float(abs(np.vdot(result, derivative))),
        weight_norm=float(np.linalg.norm(result)),
    )


def output_sinr_db(
    weights: NDArray[np.complex128],
    *,
    realized_soi_angle_deg: float,
    soi_power: float,
    true_incm: NDArray[np.complex128],
    spacing_wavelength: float = 0.5,
) -> float:
    """Evaluate Eq. (5) with the realized steering vector and true INCM."""
    vector = np.asarray(weights, dtype=np.complex128).reshape(-1)
    steering = steering_vector(
        realized_soi_angle_deg,
        vector.size,
        spacing_wavelength,
    )
    numerator = float(soi_power * abs(np.vdot(vector, steering)) ** 2)
    denominator = float(np.real(np.vdot(vector, true_incm @ vector)))
    if denominator <= 0:
        raise ValueError("output interference-plus-noise power must be positive")
    return float(10.0 * np.log10(max(numerator, np.finfo(np.float64).tiny) / denominator))
