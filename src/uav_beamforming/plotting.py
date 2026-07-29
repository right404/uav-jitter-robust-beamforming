"""Paper-style plots for saved experiment sweeps."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def save_scenario_plots(results: dict[str, Any], output_dir: str | Path) -> list[Path]:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - installation failure only
        raise RuntimeError("matplotlib is required to generate plots") from exc

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    labels = {
        "clairvoyant_mvdr": "Clairvoyant MVDR",
        "sample_mvdr_nominal": "Sample MVDR (nominal)",
        "self_centered_dcmvdr": "SC-CICR-DCMVDR",
    }
    x_labels = {
        "snr_sweep": "Input SNR (dB)",
        "jitter_sweep": "Pointing-jitter sigma (deg)",
        "snapshot_sweep": "Snapshots",
        "interferer_count_sweep": "Number of interferers",
        "inr_sweep": "Interference INR (dB)",
    }
    paths: list[Path] = []
    for name, scenario in results["scenarios"].items():
        figure, axis = plt.subplots(figsize=(6.4, 4.2))
        for method, label in labels.items():
            axis.plot(scenario["x"], scenario[method], marker="o", label=label)
        axis.set_xlabel(x_labels[name])
        axis.set_ylabel("Output SINR (dB)")
        axis.grid(True, alpha=0.3)
        axis.legend()
        figure.tight_layout()
        path = output / f"{name}.png"
        figure.savefig(path, dpi=180)
        plt.close(figure)
        paths.append(path)
    return paths
