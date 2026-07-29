# Paper-to-code mapping

Paper: *Robust UAV Beamforming Under Pointing Jitter Using Self-Centered Covariance
Reconstruction*, IEEE Signal Processing Letters, 2026.

| Paper item | Implementation |
|---|---|
| Eq. (1), ULA steering vector | `uav_beamforming.array.steering_vector` |
| Eq. (2), snapshot model | `uav_beamforming.simulation.generate_snapshots` |
| Eq. (3), ground-truth INCM | `SnapshotBatch.true_incm` |
| Eq. (4), pointing-jitter interval | `uncertainty_half_width_deg` |
| Eq. (5), output SINR | `uav_beamforming.beamformers.output_sinr_db` |
| Eq. (6), sample covariance | `SnapshotBatch.sample_covariance` |
| Eq. (7), leakage gate | `estimate_self_center` |
| Eq. (8), self-centered exclusion sector | `reconstruct_self_centered_incm` |
| Eq. (10), regularized Capon spectrum | `regularized_capon_spectrum` |
| Eq. (11), short local scan | `estimate_self_center` |
| Eq. (12), noise-floor subtraction | `reconstruct_self_centered_incm` |
| Eq. (13), reconstructed INCM | `reconstruct_self_centered_incm` |
| Eq. (15), first derivative | `steering_derivative` |
| Eq. (16), second derivative | `steering_second_derivative` |
| Eq. (22), constrained MVDR | `derivative_constrained_mvdr` |

## Paper defaults represented in configuration

- 16-element ULA with half-wavelength spacing;
- nominal SOI direction `10 deg`;
- default interferers at `-30 deg` and `60 deg`, each at `30 dB` INR;
- spatially white noise with variance `1`;
- jitter drawn from a zero-mean Gaussian in degrees;
- Capon and INCM angular grid `[-90, 90] deg` with `0.5 deg` spacing;
- uncertainty half-width `max(3 sigma_delta, 6 deg)`;
- local scan interval `theta_0 +/- 8 deg`;
- leakage gate `tau = 0.3 Delta_0`;
- Capon loading `0.01 trace(R_hat) / M`;
- norm bound `eta = 5`.

## Reproduction decisions that remain explicit

The letter gives `epsilon_b = 0.15` but does not separately state the numerical derivative bound
`delta` used in Eq. (22). `configs/paper.json` therefore exposes `derivative_bound`. This
implementation uses a documented paired Monte Carlo calibration and selects the smallest candidate
within `0.25 dB` of the best mean output SINR. The resulting project value is `delta = 20`; it is
not presented as the unpublished value used for the paper figures.

The complete angle set used when Fig. 3(a) grows from one to four interferers is not listed in the
letter. The configured angle pool is a project convention and is saved with every result.

Each Monte Carlo trial draws one realized SOI direction and holds it fixed over that trial's
snapshots. This matches the paper's realization-level model `theta = theta_0 + Delta`.
