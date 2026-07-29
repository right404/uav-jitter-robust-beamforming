"""Real visual pointing trajectory driving a simulated narrowband array."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from uav_beamforming.array import steering_vector
from uav_beamforming.beamformers import (
    derivative_constrained_mvdr,
    mvdr_weights,
    output_sinr_db,
)
from uav_beamforming.covariance import ReconstructionResult, reconstruct_self_centered_incm
from uav_beamforming.pointing import read_pointing_track, window_pointing_track
from uav_beamforming.simulation import SnapshotBatch, generate_snapshots


def _solve_guided_beamformer(
    batch: SnapshotBatch,
    *,
    nominal_angle_deg: float,
    jitter_sigma_deg: float,
    config: dict[str, Any],
) -> tuple[np.ndarray, ReconstructionResult]:
    array_config = config["array"]
    reconstruction_config = config["reconstruction"]
    optimization_config = config["optimization"]
    spacing = float(array_config["spacing_wavelength"])
    reconstruction = reconstruct_self_centered_incm(
        batch.sample_covariance,
        noise_power=batch.noise_power,
        nominal_angle_deg=nominal_angle_deg,
        jitter_sigma_deg=jitter_sigma_deg,
        spacing_wavelength=spacing,
        field_of_view_deg=tuple(reconstruction_config["field_of_view_deg"]),
        grid_step_deg=float(reconstruction_config["grid_step_deg"]),
        local_scan_half_width_deg=float(reconstruction_config["local_scan_half_width_deg"]),
        minimum_exclusion_half_width_deg=float(
            reconstruction_config["minimum_exclusion_half_width_deg"]
        ),
        jitter_sigma_multiplier=float(reconstruction_config["jitter_sigma_multiplier"]),
        gate_fraction=float(reconstruction_config["gate_fraction"]),
        loading_fraction=float(reconstruction_config["capon_loading_fraction"]),
    )
    solver = derivative_constrained_mvdr(
        reconstruction.incm,
        center_angle_deg=reconstruction.center_angle_deg,
        spacing_wavelength=spacing,
        derivative_bound=float(optimization_config["derivative_bound"]),
        weight_norm_bound=float(optimization_config["white_noise_norm_bound"]),
        solver=str(optimization_config["solver"]),
    )
    return solver.weights, reconstruction


def run_visual_prior_experiment(
    config: dict[str, Any],
    *,
    pointing_csv: str | Path,
    window_duration_s: float = 0.5,
    snapshots: int | None = None,
    wrong_prior_offset_deg: float = 20.0,
    controller_angle_deg: float | None = None,
) -> dict[str, Any]:
    """Compare fixed, visual, deliberately wrong, and clairvoyant target directions."""
    array_config = config["array"]
    simulation_config = config["simulation"]
    reconstruction_config = config["reconstruction"]
    track = read_pointing_track(pointing_csv)
    windows = window_pointing_track(
        track,
        window_duration_s=window_duration_s,
        sigma_multiplier=float(reconstruction_config["jitter_sigma_multiplier"]),
        minimum_half_width_deg=float(reconstruction_config["minimum_exclusion_half_width_deg"]),
    )
    if controller_angle_deg is None:
        controller_angle = float(windows[0].prior.nominal_angle_deg)
    else:
        controller_angle = float(controller_angle_deg)
    if not -90.0 <= controller_angle <= 90.0:
        raise ValueError("controller_angle_deg must lie in [-90, 90]")

    sensor_count = int(array_config["sensor_count"])
    spacing = float(array_config["spacing_wavelength"])
    snapshot_count = (
        int(simulation_config["default_snapshots"]) if snapshots is None else int(snapshots)
    )
    interference_angles = tuple(
        float(value) for value in simulation_config["default_interference_angles_deg"]
    )
    seed_sequences = np.random.SeedSequence(int(simulation_config["seed"]) + 700).spawn(
        len(windows)
    )
    fixed_jitter_sigma = float(simulation_config["default_jitter_sigma_deg"])
    method_names = (
        "clairvoyant_mvdr",
        "fixed_nominal_dcmvdr",
        "visual_prior_dcmvdr",
        "wrong_visual_prior_dcmvdr",
    )
    scores: dict[str, list[float]] = {name: [] for name in method_names}
    window_results: list[dict[str, Any]] = []

    for index, (window, seed_sequence) in enumerate(zip(windows, seed_sequences, strict=True)):
        trajectory_angle = float(window.prior.nominal_angle_deg)
        wrong_angle = float(
            np.clip(
                trajectory_angle + wrong_prior_offset_deg,
                -89.0,
                89.0,
            )
        )
        batch = generate_snapshots(
            rng=np.random.default_rng(seed_sequence),
            sensor_count=sensor_count,
            spacing_wavelength=spacing,
            nominal_angle_deg=controller_angle,
            jitter_sigma_deg=0.0,
            realized_soi_angle_deg=trajectory_angle,
            interference_angles_deg=interference_angles,
            snr_db=float(simulation_config["default_snr_db"]),
            inr_db=float(simulation_config["default_inr_db"]),
            snapshots=snapshot_count,
            noise_power=float(simulation_config["noise_power"]),
        )
        true_steering = steering_vector(
            trajectory_angle,
            sensor_count,
            spacing,
        )
        clairvoyant_weights = mvdr_weights(batch.true_incm, true_steering)
        fixed_weights, fixed_reconstruction = _solve_guided_beamformer(
            batch,
            nominal_angle_deg=controller_angle,
            jitter_sigma_deg=fixed_jitter_sigma,
            config=config,
        )
        visual_weights, visual_reconstruction = _solve_guided_beamformer(
            batch,
            nominal_angle_deg=trajectory_angle,
            jitter_sigma_deg=window.prior.jitter_sigma_deg,
            config=config,
        )
        wrong_weights, wrong_reconstruction = _solve_guided_beamformer(
            batch,
            nominal_angle_deg=wrong_angle,
            jitter_sigma_deg=window.prior.jitter_sigma_deg,
            config=config,
        )

        weights_by_method = {
            "clairvoyant_mvdr": clairvoyant_weights,
            "fixed_nominal_dcmvdr": fixed_weights,
            "visual_prior_dcmvdr": visual_weights,
            "wrong_visual_prior_dcmvdr": wrong_weights,
        }
        current_scores = {}
        for name, weights in weights_by_method.items():
            value = output_sinr_db(
                weights,
                realized_soi_angle_deg=trajectory_angle,
                soi_power=batch.soi_power,
                true_incm=batch.true_incm,
                spacing_wavelength=spacing,
            )
            scores[name].append(value)
            current_scores[name] = value

        window_results.append(
            {
                "window_index": index,
                **window.to_dict(),
                "trajectory_angle_deg": trajectory_angle,
                "controller_angle_deg": controller_angle,
                "wrong_visual_angle_deg": wrong_angle,
                "fixed_reconstruction_center_deg": (fixed_reconstruction.center_angle_deg),
                "visual_reconstruction_center_deg": (visual_reconstruction.center_angle_deg),
                "wrong_reconstruction_center_deg": (wrong_reconstruction.center_angle_deg),
                "output_sinr_db": current_scores,
            }
        )

    return {
        "experiment": "visual pointing trajectory driven beamforming",
        "data_lineage": {
            "pointing_input": "external angle CSV using the camera/IMU input contract",
            "array_input": "simulated narrowband snapshots driven by each visual window angle",
            "reference": "simulation ground truth",
        },
        "config": {
            "pointing_csv": str(Path(pointing_csv)),
            "window_duration_s": window_duration_s,
            "snapshots_per_window": snapshot_count,
            "controller_angle_deg": controller_angle,
            "wrong_prior_offset_deg": wrong_prior_offset_deg,
            "interference_angles_deg": list(interference_angles),
            "snr_db": float(simulation_config["default_snr_db"]),
            "inr_db": float(simulation_config["default_inr_db"]),
        },
        "mean_output_sinr_db": {name: float(np.mean(values)) for name, values in scores.items()},
        "windows": window_results,
    }


def save_visual_prior_results(
    results: dict[str, Any],
    path: str | Path,
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output


def save_visual_prior_plot(
    results: dict[str, Any],
    path: str | Path,
) -> Path:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - installation failure only
        raise RuntimeError("matplotlib is required to generate plots") from exc

    windows = results["windows"]
    times = np.asarray([window["center_s"] for window in windows])
    trajectory = np.asarray([window["trajectory_angle_deg"] for window in windows])
    fixed = np.asarray([window["controller_angle_deg"] for window in windows])
    visual_center = np.asarray([window["visual_reconstruction_center_deg"] for window in windows])
    labels = {
        "clairvoyant_mvdr": "Clairvoyant MVDR",
        "fixed_nominal_dcmvdr": "Fixed nominal",
        "visual_prior_dcmvdr": "Visual prior",
        "wrong_visual_prior_dcmvdr": "Wrong visual prior",
    }

    figure, axes = plt.subplots(2, 1, figsize=(8.0, 7.0), sharex=True)
    axes[0].plot(times, trajectory, marker="o", label="Input pointing angle")
    axes[0].plot(times, fixed, linestyle="--", label="Fixed controller angle")
    axes[0].plot(
        times,
        visual_center,
        marker=".",
        linestyle=":",
        label="Visual-guided reconstruction center",
    )
    axes[0].set_ylabel("Angle (deg)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    for method, label in labels.items():
        values = [window["output_sinr_db"][method] for window in windows]
        axes[1].plot(times, values, marker="o", label=label)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Output SINR (dB)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    figure.tight_layout()

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output
