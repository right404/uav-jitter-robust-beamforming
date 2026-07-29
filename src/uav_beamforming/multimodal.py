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

VISUAL_PRIOR_METHODS = (
    "clairvoyant_mvdr",
    "fixed_nominal_dcmvdr",
    "visual_prior_dcmvdr",
    "wrong_visual_prior_dcmvdr",
)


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
    scores: dict[str, list[float]] = {name: [] for name in VISUAL_PRIOR_METHODS}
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
            "sensor_count": sensor_count,
            "spacing_wavelength": spacing,
            "window_duration_s": window_duration_s,
            "snapshots_per_window": snapshot_count,
            "controller_angle_deg": controller_angle,
            "wrong_prior_offset_deg": wrong_prior_offset_deg,
            "interference_angles_deg": list(interference_angles),
            "snr_db": float(simulation_config["default_snr_db"]),
            "inr_db": float(simulation_config["default_inr_db"]),
        },
        "input_summary": {
            "observation_count": track.sample_count,
            "duration_s": float(track.timestamps_s[-1] - track.timestamps_s[0]),
            "angle_min_deg": float(np.min(track.angles_deg)),
            "angle_max_deg": float(np.max(track.angles_deg)),
            "mean_confidence": float(np.mean(track.confidences)),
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


def _distribution_summary(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    trial_std = float(np.std(array, ddof=1)) if array.size > 1 else 0.0
    return {
        "values_db": [float(value) for value in array],
        "mean_db": float(np.mean(array)),
        "trial_std_db": trial_std,
        "min_db": float(np.min(array)),
        "max_db": float(np.max(array)),
    }


def summarize_visual_prior_runs(
    result_paths: list[str | Path],
    *,
    pointing_source: str = "webcam ArUco bearing tracks",
) -> dict[str, Any]:
    """Aggregate repeated visual-prior runs without publishing raw pointing tracks."""
    if len(result_paths) < 2:
        raise ValueError("at least two visual-prior result files are required")

    runs: list[dict[str, Any]] = []
    loaded_results: list[dict[str, Any]] = []
    for index, path in enumerate(result_paths, start=1):
        result_path = Path(path)
        if not result_path.exists():
            raise FileNotFoundError(f"visual-prior result not found: {result_path}")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if not all(name in result.get("mean_output_sinr_db", {}) for name in VISUAL_PRIOR_METHODS):
            raise ValueError(f"missing visual-prior methods in {result_path}")
        if "input_summary" not in result:
            raise ValueError(
                f"{result_path} predates input summaries; rerun run-visual-prior first"
            )
        loaded_results.append(result)
        runs.append(
            {
                "trial": index,
                "source_result": result_path.as_posix(),
                "input_summary": result["input_summary"],
                "window_count": len(result["windows"]),
                "mean_output_sinr_db": result["mean_output_sinr_db"],
            }
        )

    method_values = {
        name: [float(run["mean_output_sinr_db"][name]) for run in runs]
        for name in VISUAL_PRIOR_METHODS
    }
    visual_values = np.asarray(method_values["visual_prior_dcmvdr"])
    fixed_values = np.asarray(method_values["fixed_nominal_dcmvdr"])
    wrong_values = np.asarray(method_values["wrong_visual_prior_dcmvdr"])
    reference_values = np.asarray(method_values["clairvoyant_mvdr"])
    comparisons = {
        "visual_minus_fixed": _distribution_summary(list(visual_values - fixed_values)),
        "visual_minus_wrong": _distribution_summary(list(visual_values - wrong_values)),
        "reference_minus_visual": _distribution_summary(list(reference_values - visual_values)),
    }

    first_result = loaded_results[0]
    config_keys = (
        "sensor_count",
        "spacing_wavelength",
        "window_duration_s",
        "snapshots_per_window",
        "wrong_prior_offset_deg",
        "interference_angles_deg",
        "snr_db",
        "inr_db",
    )
    controlled_config = {key: first_result["config"][key] for key in config_keys}
    for path, result in zip(result_paths[1:], loaded_results[1:], strict=True):
        candidate = {key: result["config"][key] for key in config_keys}
        if candidate != controlled_config:
            raise ValueError(f"controlled configuration differs in {Path(path)}")

    return {
        "experiment": "repeated visual-prior beamforming closed-loop evaluation",
        "data_lineage": {
            "pointing_input": pointing_source,
            "published_input": "aggregate metadata only; raw angle tracks are not committed",
            "array_input": "simulated narrowband snapshots driven by each visual window angle",
            "reference": "simulation ground truth",
        },
        "run_count": len(runs),
        "total_visual_observations": int(
            sum(run["input_summary"]["observation_count"] for run in runs)
        ),
        "total_windows": int(sum(run["window_count"] for run in runs)),
        "total_track_duration_s": float(sum(run["input_summary"]["duration_s"] for run in runs)),
        "controlled_config": controlled_config,
        "methods": {name: _distribution_summary(values) for name, values in method_values.items()},
        "comparisons": comparisons,
        "runs": runs,
    }


def save_visual_prior_summary_plot(
    summary: dict[str, Any],
    path: str | Path,
) -> Path:
    """Save a compact repeated-run plot for the public project page."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - installation failure only
        raise RuntimeError("matplotlib is required to generate plots") from exc

    labels = {
        "clairvoyant_mvdr": "Clairvoyant reference",
        "visual_prior_dcmvdr": "Visual prior",
        "fixed_nominal_dcmvdr": "Fixed direction",
        "wrong_visual_prior_dcmvdr": "Wrong visual prior",
    }
    colors = {
        "clairvoyant_mvdr": "#1f77b4",
        "visual_prior_dcmvdr": "#2ca02c",
        "fixed_nominal_dcmvdr": "#ff7f0e",
        "wrong_visual_prior_dcmvdr": "#d62728",
    }
    trials = np.arange(1, int(summary["run_count"]) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))

    for method, label in labels.items():
        values = summary["methods"][method]["values_db"]
        axes[0].plot(
            trials,
            values,
            marker="o",
            linewidth=2.0,
            color=colors[method],
            label=label,
        )
    axes[0].set_xticks(trials)
    axes[0].set_xlabel("Repeated webcam trial")
    axes[0].set_ylabel("Mean output SINR (dB)")
    axes[0].set_title("Closed-loop performance")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    comparison_names = ("visual_minus_fixed", "visual_minus_wrong")
    comparison_labels = ("Visual - fixed", "Visual - wrong prior")
    width = 0.34
    offsets = (-width / 2.0, width / 2.0)
    comparison_colors = ("#ff7f0e", "#d62728")
    for name, label, offset, color in zip(
        comparison_names,
        comparison_labels,
        offsets,
        comparison_colors,
        strict=True,
    ):
        values = summary["comparisons"][name]["values_db"]
        axes[1].bar(trials + offset, values, width=width, color=color, label=label)
    axes[1].set_xticks(trials)
    axes[1].set_xlabel("Repeated webcam trial")
    axes[1].set_ylabel("Output SINR gain (dB)")
    axes[1].set_title("Benefit of the correct visual direction")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    figure.suptitle(
        f"{summary['total_visual_observations']} visual observations, "
        f"{summary['total_windows']} beamforming windows"
    )
    figure.tight_layout()
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output
