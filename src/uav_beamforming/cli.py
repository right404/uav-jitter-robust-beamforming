"""Command-line entry points."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from uav_beamforming.experiment import (
    load_config,
    run_paper_experiments,
    save_results,
    tune_derivative_bound,
)
from uav_beamforming.plotting import save_scenario_plots
from uav_beamforming.pointing import read_pointing_csv
from uav_beamforming.validation import verify_saved_results
from uav_beamforming.vision import generate_aruco_marker, record_pointing_track


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="uav-beamforming",
        description="Reproduce self-centered robust UAV beamforming experiments.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    reproduce = subparsers.add_parser("reproduce", help="run the paper scenarios")
    reproduce.add_argument("--config", default="configs/paper.json")
    reproduce.add_argument(
        "--output-dir",
        default="artifacts/paper_reproduction",
    )
    reproduce.add_argument("--quick", action="store_true")
    reproduce.add_argument("--no-plots", action="store_true")

    pointing = subparsers.add_parser(
        "pointing-prior",
        help="convert a camera/IMU angle track into a beamforming prior",
    )
    pointing.add_argument("--csv", required=True)
    pointing.add_argument(
        "--output",
        default="artifacts/pointing_prior.json",
    )

    marker = subparsers.add_parser(
        "make-marker",
        help="generate a printable ArUco target for the visual pointing demo",
    )
    marker.add_argument("--marker-id", type=int, default=0)
    marker.add_argument("--size-px", type=int, default=800)
    marker.add_argument("--output", default="data/aruco_0.png")

    camera = subparsers.add_parser(
        "camera-track",
        help="record an ArUco visual-bearing track from a webcam",
    )
    camera.add_argument("--camera-index", type=int, default=0)
    camera.add_argument("--marker-id", type=int, default=0)
    camera.add_argument("--hfov-deg", type=float, default=60.0)
    camera.add_argument("--duration", type=float, default=15.0)
    camera.add_argument("--output", default="data/pointing_track.csv")
    camera.add_argument("--no-preview", action="store_true")

    tuning = subparsers.add_parser(
        "tune-delta",
        help="calibrate the derivative bound with paired Monte Carlo trials",
    )
    tuning.add_argument("--config", default="configs/paper.json")
    tuning.add_argument(
        "--output",
        default="artifacts/calibration/derivative_bound_selection.json",
    )
    tuning.add_argument("--trials-per-condition", type=int, default=8)

    verification = subparsers.add_parser(
        "verify-results",
        help="verify saved full-run and derivative-calibration artifacts",
    )
    verification.add_argument("--config", default="configs/paper.json")
    verification.add_argument(
        "--results",
        default="artifacts/paper_full/results.json",
    )
    verification.add_argument(
        "--calibration",
        default="artifacts/calibration/derivative_bound_selection.json",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "reproduce":
        config = load_config(args.config)
        results = run_paper_experiments(config, quick=args.quick)
        output_dir = Path(args.output_dir)
        result_path = save_results(results, output_dir / "results.json")
        print(f"saved {result_path}")
        if not args.no_plots:
            for path in save_scenario_plots(results, output_dir):
                print(f"saved {path}")
        return 0

    if args.command == "make-marker":
        path = generate_aruco_marker(
            args.output,
            marker_id=args.marker_id,
            size_px=args.size_px,
        )
        print(f"saved {path}")
        return 0

    if args.command == "camera-track":
        count = record_pointing_track(
            args.output,
            camera_index=args.camera_index,
            marker_id=args.marker_id,
            horizontal_fov_deg=args.hfov_deg,
            duration_s=args.duration,
            preview=not args.no_preview,
        )
        print(f"saved {count} visual observations to {args.output}")
        return 0

    if args.command == "tune-delta":
        config = load_config(args.config)
        calibration = tune_derivative_bound(
            config,
            trials_per_condition=args.trials_per_condition,
        )
        path = save_results(calibration, args.output)
        print(json.dumps(calibration, ensure_ascii=False, indent=2))
        print(f"saved {path}")
        return 0

    if args.command == "verify-results":
        summary = verify_saved_results(
            config_path=args.config,
            results_path=args.results,
            calibration_path=args.calibration,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    prior = read_pointing_csv(args.csv)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(prior.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(prior.to_dict(), ensure_ascii=False, indent=2))
    return 0
