"""Monte Carlo runners for the paper scenarios."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from uav_beamforming.array import steering_vector
from uav_beamforming.beamformers import (
    derivative_constrained_mvdr,
    mvdr_weights,
    output_sinr_db,
)
from uav_beamforming.covariance import reconstruct_self_centered_incm
from uav_beamforming.simulation import generate_snapshots


@dataclass(frozen=True)
class TrialScores:
    clairvoyant_mvdr: float
    sample_mvdr_nominal: float
    self_centered_dcmvdr: float
    realized_soi_angle_deg: float
    local_peak_angle_deg: float
    center_angle_deg: float


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _single_trial(
    *,
    rng: np.random.Generator,
    config: dict[str, Any],
    snr_db: float,
    jitter_sigma_deg: float,
    snapshots: int,
    interference_angles_deg: tuple[float, ...],
    inr_db: float,
) -> TrialScores:
    array_config = config["array"]
    simulation_config = config["simulation"]
    reconstruction_config = config["reconstruction"]
    optimization_config = config["optimization"]

    sensor_count = int(array_config["sensor_count"])
    spacing = float(array_config["spacing_wavelength"])
    nominal = float(array_config["nominal_angle_deg"])
    batch = generate_snapshots(
        rng=rng,
        sensor_count=sensor_count,
        spacing_wavelength=spacing,
        nominal_angle_deg=nominal,
        jitter_sigma_deg=jitter_sigma_deg,
        interference_angles_deg=interference_angles_deg,
        snr_db=snr_db,
        inr_db=inr_db,
        snapshots=snapshots,
        noise_power=float(simulation_config["noise_power"]),
    )
    reconstruction = reconstruct_self_centered_incm(
        batch.sample_covariance,
        noise_power=batch.noise_power,
        nominal_angle_deg=nominal,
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

    true_steering = steering_vector(
        batch.realized_soi_angle_deg,
        sensor_count,
        spacing,
    )
    nominal_steering = steering_vector(nominal, sensor_count, spacing)
    clairvoyant = mvdr_weights(batch.true_incm, true_steering)
    sample_loading = float(
        reconstruction_config["capon_loading_fraction"]
        * np.real(np.trace(batch.sample_covariance))
        / sensor_count
    )
    sample = mvdr_weights(
        batch.sample_covariance,
        nominal_steering,
        diagonal_loading=sample_loading,
    )
    proposed = derivative_constrained_mvdr(
        reconstruction.incm,
        center_angle_deg=reconstruction.center_angle_deg,
        spacing_wavelength=spacing,
        derivative_bound=float(optimization_config["derivative_bound"]),
        weight_norm_bound=float(optimization_config["white_noise_norm_bound"]),
        solver=str(optimization_config["solver"]),
    )

    def score(weights: np.ndarray) -> float:
        return output_sinr_db(
            weights,
            realized_soi_angle_deg=batch.realized_soi_angle_deg,
            soi_power=batch.soi_power,
            true_incm=batch.true_incm,
            spacing_wavelength=spacing,
        )

    return TrialScores(
        clairvoyant_mvdr=score(clairvoyant),
        sample_mvdr_nominal=score(sample),
        self_centered_dcmvdr=score(proposed.weights),
        realized_soi_angle_deg=batch.realized_soi_angle_deg,
        local_peak_angle_deg=reconstruction.local_peak_angle_deg,
        center_angle_deg=reconstruction.center_angle_deg,
    )


def _sweep(
    values: list[float | int],
    *,
    trials: int,
    seed: int,
    trial_arguments: Any,
) -> dict[str, list[float]]:
    methods = ["clairvoyant_mvdr", "sample_mvdr_nominal", "self_centered_dcmvdr"]
    result: dict[str, list[float]] = {"x": [float(value) for value in values]}
    result.update({method: [] for method in methods})
    seed_sequence = np.random.SeedSequence(seed)
    child_sequences = seed_sequence.spawn(len(values) * trials)
    child_index = 0

    for value in values:
        scores: dict[str, list[float]] = {method: [] for method in methods}
        for _ in range(trials):
            rng = np.random.default_rng(child_sequences[child_index])
            child_index += 1
            trial = trial_arguments(value, rng)
            for method in methods:
                scores[method].append(float(getattr(trial, method)))
        for method in methods:
            result[method].append(float(np.mean(scores[method])))
    return result


def run_paper_experiments(
    config: dict[str, Any],
    *,
    quick: bool = False,
) -> dict[str, Any]:
    simulation = config["simulation"]
    experiments = config["experiments"]
    seed = int(simulation["seed"])
    default_angles = tuple(float(value) for value in simulation["default_interference_angles_deg"])
    default_snr = float(simulation["default_snr_db"])
    default_inr = float(simulation["default_inr_db"])
    default_snapshots = int(simulation["default_snapshots"])
    default_jitter = float(simulation["default_jitter_sigma_deg"])

    def trial_count(full_count: int) -> int:
        return min(full_count, 3) if quick else full_count

    scenario_1_values = [float(value) for value in experiments["scenario_1_snr_db"]]
    scenario_1 = _sweep(
        scenario_1_values,
        trials=trial_count(int(experiments["scenario_1_trials"])),
        seed=seed,
        trial_arguments=lambda value, rng: _single_trial(
            rng=rng,
            config=config,
            snr_db=float(value),
            jitter_sigma_deg=default_jitter,
            snapshots=default_snapshots,
            interference_angles_deg=default_angles,
            inr_db=default_inr,
        ),
    )

    jitter_values = [float(value) for value in experiments["scenario_2_jitter_sigma_deg"]]
    scenario_2a = _sweep(
        jitter_values,
        trials=trial_count(int(experiments["scenario_2_jitter_trials"])),
        seed=seed + 1,
        trial_arguments=lambda value, rng: _single_trial(
            rng=rng,
            config=config,
            snr_db=default_snr,
            jitter_sigma_deg=float(value),
            snapshots=default_snapshots,
            interference_angles_deg=default_angles,
            inr_db=default_inr,
        ),
    )

    snapshot_values = [int(value) for value in experiments["scenario_2_snapshots"]]
    scenario_2b = _sweep(
        snapshot_values,
        trials=trial_count(int(experiments["scenario_2_snapshot_trials"])),
        seed=seed + 2,
        trial_arguments=lambda value, rng: _single_trial(
            rng=rng,
            config=config,
            snr_db=default_snr,
            jitter_sigma_deg=default_jitter,
            snapshots=int(value),
            interference_angles_deg=default_angles,
            inr_db=default_inr,
        ),
    )

    angle_pool = tuple(float(value) for value in simulation["scenario_3_angle_pool_deg"])
    interferer_counts = [int(value) for value in experiments["scenario_3_interferer_counts"]]
    scenario_3a = _sweep(
        interferer_counts,
        trials=trial_count(int(experiments["scenario_3_trials"])),
        seed=seed + 3,
        trial_arguments=lambda value, rng: _single_trial(
            rng=rng,
            config=config,
            snr_db=default_snr,
            jitter_sigma_deg=default_jitter,
            snapshots=default_snapshots,
            interference_angles_deg=angle_pool[: int(value)],
            inr_db=default_inr,
        ),
    )

    inr_values = [float(value) for value in experiments["scenario_3_inr_db"]]
    scenario_3b = _sweep(
        inr_values,
        trials=trial_count(int(experiments["scenario_3_trials"])),
        seed=seed + 4,
        trial_arguments=lambda value, rng: _single_trial(
            rng=rng,
            config=config,
            snr_db=default_snr,
            jitter_sigma_deg=default_jitter,
            snapshots=default_snapshots,
            interference_angles_deg=default_angles,
            inr_db=float(value),
        ),
    )

    return {
        "paper": {
            "title": (
                "Robust UAV Beamforming Under Pointing Jitter Using "
                "Self-Centered Covariance Reconstruction"
            ),
            "doi": "10.1109/LSP.2026.3692443",
        },
        "quick_mode": quick,
        "config": config,
        "scenarios": {
            "snr_sweep": scenario_1,
            "jitter_sweep": scenario_2a,
            "snapshot_sweep": scenario_2b,
            "interferer_count_sweep": scenario_3a,
            "inr_sweep": scenario_3b,
        },
    }


def tune_derivative_bound(
    config: dict[str, Any],
    *,
    candidates: tuple[float, ...] = (0.15, 0.5, 1, 2, 5, 10, 15, 20, 30, 50),
    trials_per_condition: int = 8,
    tolerance_db: float = 0.25,
) -> dict[str, Any]:
    """Select the tightest derivative bound in a near-optimal SINR plateau."""
    if trials_per_condition < 1:
        raise ValueError("trials_per_condition must be positive")
    if tolerance_db < 0:
        raise ValueError("tolerance_db must be nonnegative")
    if not candidates or any(candidate <= 0 for candidate in candidates):
        raise ValueError("candidates must contain positive values")

    simulation = config["simulation"]
    conditions = (
        {"jitter_sigma_deg": 1.0, "snapshots": 100},
        {"jitter_sigma_deg": 3.0, "snapshots": 100},
        {"jitter_sigma_deg": 6.0, "snapshots": 100},
        {"jitter_sigma_deg": 3.0, "snapshots": 20},
        {"jitter_sigma_deg": 3.0, "snapshots": 500},
    )
    seed = 9017
    seed_sequences = np.random.SeedSequence(seed).spawn(len(conditions) * trials_per_condition)
    default_angles = tuple(float(value) for value in simulation["default_interference_angles_deg"])
    rows: list[dict[str, float]] = []

    for candidate in candidates:
        candidate_config = copy.deepcopy(config)
        candidate_config["optimization"]["derivative_bound"] = float(candidate)
        scores: list[float] = []
        clairvoyant_gaps: list[float] = []
        seed_index = 0
        for condition in conditions:
            for _ in range(trials_per_condition):
                rng = np.random.default_rng(seed_sequences[seed_index])
                seed_index += 1
                trial = _single_trial(
                    rng=rng,
                    config=candidate_config,
                    snr_db=float(simulation["default_snr_db"]),
                    jitter_sigma_deg=float(condition["jitter_sigma_deg"]),
                    snapshots=int(condition["snapshots"]),
                    interference_angles_deg=default_angles,
                    inr_db=float(simulation["default_inr_db"]),
                )
                scores.append(trial.self_centered_dcmvdr)
                clairvoyant_gaps.append(trial.clairvoyant_mvdr - trial.self_centered_dcmvdr)
        rows.append(
            {
                "derivative_bound": float(candidate),
                "mean_output_sinr_db": float(np.mean(scores)),
                "p10_output_sinr_db": float(np.percentile(scores, 10)),
                "std_output_sinr_db": float(np.std(scores)),
                "mean_clairvoyant_gap_db": float(np.mean(clairvoyant_gaps)),
            }
        )

    best_mean = max(row["mean_output_sinr_db"] for row in rows)
    threshold = best_mean - tolerance_db
    eligible = [row for row in rows if row["mean_output_sinr_db"] >= threshold]
    selected = min(eligible, key=lambda row: row["derivative_bound"])
    return {
        "selection_rule": (
            "smallest derivative bound within tolerance_db of the best "
            "paired-Monte-Carlo mean output SINR"
        ),
        "seed": seed,
        "trials_per_condition": trials_per_condition,
        "conditions": list(conditions),
        "tolerance_db": tolerance_db,
        "best_mean_output_sinr_db": best_mean,
        "selected_derivative_bound": selected["derivative_bound"],
        "selected_mean_output_sinr_db": selected["mean_output_sinr_db"],
        "distance_from_best_db": best_mean - selected["mean_output_sinr_db"],
        "candidates": rows,
    }


def save_results(results: dict[str, Any], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return output
