# UAV Pointing-Jitter Robust Beamforming

This repository is a clean-room Python reproduction of my IEEE Signal Processing Letters paper:

> S. Chen, X. Zhang, S. Li, Z. Wang, and W. Deng, “Robust UAV Beamforming Under
> Pointing Jitter Using Self-Centered Covariance Reconstruction,”
> *IEEE Signal Processing Letters*, vol. 33, 2026,
> doi: [10.1109/LSP.2026.3692443](https://doi.org/10.1109/LSP.2026.3692443).

The problem is simple to state: a compact array carried by a UAV does not always point exactly
where its controller says it points. Under strong interference and limited snapshots, that angular
jitter can move the desired signal into the covariance-reconstruction region and make a
minimum-variance beamformer suppress its own target.

The implementation follows the two parts of the paper:

1. a short local Capon scan recenters the desired-signal exclusion sector before reconstructing the
   interference-plus-noise covariance matrix;
2. a derivative-constrained MVDR design keeps the mainlobe locally stable and uses a
   white-noise-gain bound to avoid excessive noise amplification.

## Current status

- ULA steering vector and first/second angular derivatives;
- narrowband snapshot simulation with pointing jitter and strong interferers;
- regularized Capon spectrum and self-centered INCM reconstruction;
- clairvoyant, sample-covariance and derivative-constrained MVDR implementations;
- paper parameter file and Monte Carlo experiment runner;
- webcam/IMU angle-track input and a visual-prior beamforming closed loop;
- repeated-run aggregation with machine-readable evidence;
- deterministic tests for array calculus, covariance reconstruction and pointing priors.

The IEEE PDF is intentionally excluded from the repository. Equations are reimplemented from
scratch and mapped to code in [`docs/PAPER_MAPPING.md`](docs/PAPER_MAPPING.md).

## Install

```powershell
conda create -n uav_beamforming python=3.11 pip -y
conda activate uav_beamforming
python -m pip install -e ".[dev]"
```

## Run

A quick smoke experiment uses fewer Monte Carlo trials:

```powershell
python -m uav_beamforming reproduce --quick
```

The paper-sized run uses the trial counts recorded in `configs/paper.json`:

```powershell
python -m uav_beamforming reproduce
python -m uav_beamforming verify-results
```

Results are written as JSON and PNG files under `artifacts/paper_reproduction/`.

## Full Monte Carlo result

The full run uses the trial counts in the letter: 100 trials for the SNR sweep, 50 for the jitter
sweep, and 30 for the snapshot sweep.

| Condition | SC-CICR-DCMVDR output SINR |
|---|---:|
| `SNR=10 dB`, `sigma_delta=3 deg`, `N=100` | **20.82 dB** |
| jitter sweep from `1 deg` to `6 deg` | **21.31 to 19.84 dB** |
| only `10` snapshots | **20.86 dB** |
| `4` interferers at `30 dB` INR | **20.56 dB** |
| two interferers at `40 dB` INR | **20.56 dB** |

![Output SINR versus input SNR](artifacts/paper_full/snr_sweep.png)

![Robustness to pointing jitter](artifacts/paper_full/jitter_sweep.png)

The complete machine-readable output is
[`artifacts/paper_full/results.json`](artifacts/paper_full/results.json). The plots show three
methods that are implemented and tested in this repository: the ground-truth-covariance
clairvoyant reference, nominal sample-covariance MVDR, and SC-CICR-DCMVDR. I have not copied
external baseline implementations solely to recreate the legend of the published figures.

## Webcam-driven visual-prior result

I recorded three independent webcam ArUco bearing tracks and used each 0.5-second visual window to
drive the same 16-element narrowband array model. Each window compares four conditions on identical
array snapshots: a fixed controller direction, the measured visual direction, a deliberately
20-degree-shifted visual direction, and a clairvoyant simulation reference.

| Metric | Three-run result |
|---|---:|
| webcam bearing observations | **1,080** |
| beamforming windows | **80** |
| total measured track duration | **39.12 s** |
| visual-prior output SINR | **21.26 +/- 0.03 dB** |
| visual-prior gain over fixed direction | **8.22 to 19.04 dB** |
| mean gain over fixed direction | **14.06 dB** |
| mean gain over the shifted visual prior | **34.12 dB** |
| gap to the clairvoyant simulation reference | **0.73 dB** |

![Repeated webcam visual-prior evaluation](artifacts/visual_prior_summary/summary.png)

The aggregate result, including per-run values and data lineage, is saved in
[`artifacts/visual_prior_summary/summary.json`](artifacts/visual_prior_summary/summary.json).
Raw angle tracks are not committed.

This is a hardware-in-the-loop pointing experiment: the bearing tracks are measured with a webcam,
while the 16-channel narrowband snapshots and reference covariance are simulated. It demonstrates
that the external direction prior is connected to target selection, INCM reconstruction and the
final beamformer. It is not presented as a synchronized camera-array flight test.

After recording repeated local runs, regenerate the public summary with:

```powershell
python -m uav_beamforming summarize-visual-prior `
  --results artifacts/visual_prior/results.json `
            artifacts/visual_prior_trial2/results.json `
            artifacts/visual_prior_trial3/results.json
```

To convert a visual or inertial pointing-angle track into the nominal direction and jitter interval
used by the beamformer:

```powershell
python -m pip install -e ".[vision]"
python -m uav_beamforming make-marker --output data/aruco_0.png
python -m uav_beamforming camera-track --duration 15
python -m uav_beamforming pointing-prior --csv data/pointing_track.csv
python -m uav_beamforming run-visual-prior --csv data/pointing_track.csv
```

The CSV schema is:

```text
timestamp_s,angle_deg,confidence
0.00,9.8,0.95
0.04,10.2,0.94
```

This interface is the bridge for the multimodal extension: camera/IMU measurements describe where
the platform is pointing and how uncertain that estimate is; array snapshots provide the spatial
covariance used for interference suppression.

`camera-track` uses a printed ArUco marker as a reproducible visual target. Display or print the
complete generated image, including its white quiet zone, and keep the marker fully inside the
camera frame. The horizontal camera
field of view is configurable; for metric-grade measurements it should be replaced with calibrated
camera intrinsics. The saved CSV keeps the raw timestamp, visual bearing and detection confidence,
so the multimodal input can be inspected independently of the beamformer.

`run-visual-prior` closes the experiment loop. It splits the measured track into time windows and
uses each visual angle to drive a narrowband array simulation. Every window reuses the same array
snapshots for four target-selection conditions:

- fixed controller direction;
- measured visual direction;
- deliberately shifted visual direction;
- clairvoyant simulation reference.

The result JSON labels the data lineage explicitly: the pointing trajectory is measured by the
camera, while the multichannel array snapshots and reference direction are simulated. This is a
trajectory-driven multimodal experiment, not a claim of synchronized UAV camera-array hardware.

## Reproduction notes

The paper explicitly reports `epsilon_b = 0.15` and `eta = 5`, but does not separately state the
numerical value used for the derivative bound `delta` in problem (22). The implementation exposes
`derivative_bound` in `configs/paper.json` instead of hiding that ambiguity in code.

For this clean-room implementation I selected `delta = 20` with a paired Monte Carlo calibration:
candidate values were evaluated at jitter levels `1/3/6 deg` and snapshot counts `20/100/500`.
The rule chooses the smallest bound within `0.25 dB` of the best mean output SINR. `delta = 20`
was `0.19 dB` from the performance plateau while the derivative constraint remained active. This
is a project calibration value, not a claim about the unpublished setting used to draw the paper.

The selection can be regenerated with:

```powershell
python -m uav_beamforming tune-delta
```

The saved evidence is
[`artifacts/calibration/derivative_bound_selection.json`](artifacts/calibration/derivative_bound_selection.json).

Scenario 3 varies the number of interferers but does not list every added interferer angle in the
letter. Those angles are therefore explicit configuration values here and are not presented as
publisher-specified parameters.

## Tests

```powershell
ruff check .
ruff format --check .
pytest
```
