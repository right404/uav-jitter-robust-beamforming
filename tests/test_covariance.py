import numpy as np

from uav_beamforming.covariance import reconstruct_self_centered_incm
from uav_beamforming.simulation import generate_snapshots


def test_reconstructed_incm_is_hermitian_positive_definite() -> None:
    rng = np.random.default_rng(5)
    batch = generate_snapshots(rng=rng, snapshots=200, jitter_sigma_deg=2.0)
    result = reconstruct_self_centered_incm(
        batch.sample_covariance,
        noise_power=batch.noise_power,
        nominal_angle_deg=10.0,
        jitter_sigma_deg=2.0,
    )
    np.testing.assert_allclose(result.incm, result.incm.conj().T, atol=1e-10)
    assert float(np.min(np.linalg.eigvalsh(result.incm))) > 0.0


def test_self_center_stays_in_local_scan_region() -> None:
    rng = np.random.default_rng(7)
    batch = generate_snapshots(rng=rng, snapshots=100)
    result = reconstruct_self_centered_incm(
        batch.sample_covariance,
        noise_power=batch.noise_power,
        nominal_angle_deg=10.0,
        jitter_sigma_deg=3.0,
    )
    assert 2.0 <= result.local_peak_angle_deg <= 18.0
    assert result.center_angle_deg in {10.0, result.local_peak_angle_deg}
    assert result.exclusion_half_width_deg == 9.0


def test_reconstruction_retains_strong_interference_energy() -> None:
    rng = np.random.default_rng(11)
    batch = generate_snapshots(
        rng=rng,
        snapshots=1000,
        jitter_sigma_deg=0.0,
        interference_angles_deg=(-30.0,),
        inr_db=30.0,
    )
    result = reconstruct_self_centered_incm(
        batch.sample_covariance,
        noise_power=batch.noise_power,
        nominal_angle_deg=10.0,
        jitter_sigma_deg=0.0,
    )
    strongest_eigenvalue = float(np.max(np.linalg.eigvalsh(result.incm)))
    assert strongest_eigenvalue > 1000.0


def test_snapshot_generator_accepts_measured_realized_angle() -> None:
    batch = generate_snapshots(
        rng=np.random.default_rng(17),
        nominal_angle_deg=0.0,
        jitter_sigma_deg=20.0,
        realized_soi_angle_deg=12.5,
        snapshots=20,
    )
    assert batch.realized_soi_angle_deg == 12.5
