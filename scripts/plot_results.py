"""Analysis figures per README §7: calibration-vs-S comparison and elbow fit.

Reads results/metrics/full_sweep_valfix.json (all three dropout rates,
temperature scaling fit on a held-out val split — see §10's 2026-08-14
data-leakage fix) and writes figures to results/figures/.

NOTE on the Pareto frontier: the true latency-calibration Pareto plot needs
results/metrics/latency_profile.json from run_latency_profile.py, which must
run on a dedicated GPU (RunPod, README §6) — Kaggle's shared/virtualized GPUs
invalidate sub-millisecond timing. That has not been run yet. Until it has,
this script plots ECE against S itself (MC-sample count) as an interim proxy
for inference cost, clearly labeled as such, across all three dropout rates
tested. Swap in real latency once run_latency_profile.py has been run.

Usage:
  python scripts/plot_results.py --config configs/base.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

from tslimits.analysis.elbow import fit_elbow_curve

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def sweep_to_arrays(sweep: dict, S_values: list[int]) -> tuple[np.ndarray, np.ndarray]:
    ece = np.array([sweep[f"S={s}"]["ece"] for s in S_values])
    return np.array(S_values, dtype=np.float64), ece


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    metrics_dir = ROOT / cfg["output"]["metrics_dir"]
    figures_dir = ROOT / cfg["output"]["figures_dir"]
    figures_dir.mkdir(parents=True, exist_ok=True)

    S_values = cfg["mc_dropout"]["sample_sweep"]

    with open(metrics_dir / "full_sweep_valfix.json") as f:
        full_sweep = json.load(f)

    runs = {name: entry["sweep"] for name, entry in full_sweep.items()}
    # sort by dropout rate for consistent legend/color order
    runs = dict(sorted(runs.items(), key=lambda kv: float(kv[0].split("=")[1])))

    latency_path = metrics_dir / "latency_profile.json"
    have_latency = latency_path.exists()
    if have_latency:
        with open(latency_path) as f:
            latency_profile = json.load(f)
        x_label = "Latency (ms, median, log scale)"
        x_scale = "log"
    else:
        print("WARNING: results/metrics/latency_profile.json not found — "
              "run_latency_profile.py has not been run on dedicated hardware yet "
              "(README §6). Plotting ECE vs. S as an interim proxy for cost.")
        x_label = "MC samples S (proxy for inference cost — pending RunPod latency profiling)"
        x_scale = "linear"

    # ECE vs cost, one line per dropout rate, temperature scaling as a star.
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(runs)))
    elbow_fits = {}

    for color, (name, sweep) in zip(colors, runs.items()):
        S_arr, ece_arr = sweep_to_arrays(sweep, S_values)
        if have_latency:
            x_arr = np.array([latency_profile[f"S={int(s)}"]["median_ms"] for s in S_arr])
        else:
            x_arr = S_arr
        ax.plot(x_arr, ece_arr, "o-", color=color, label=f"{name} (MC-Dropout)")

        temp = sweep["temperature_scaling"]
        temp_x = x_arr[0] if not have_latency else latency_profile["S=0"]["median_ms"]
        ax.scatter([temp_x], [temp["ece"]], marker="*", s=200, color=color,
                   edgecolor="black", zorder=5,
                   label=f"{name} (temp scaling, T={temp['temperature']:.3f})")

        a, b = fit_elbow_curve(S_arr, ece_arr)
        elbow_fits[name] = {"fit_a": a, "fit_b": b}
        print(f"{name}: ECE ~= {a:.4f} + {b:.4f}/S | S=0 ECE={sweep['S=0']['ece']:.4f} | "
              f"temp-scaling ECE={temp['ece']:.4f}")

    if x_scale == "log":
        ax.set_xscale("log")
    ax.set_xlabel(x_label)
    ax.set_ylabel("ECE")
    title = "Calibration vs. inference cost, across dropout rates"
    if not have_latency:
        title += "\n(interim: x-axis is S, not calibrated latency)"
    ax.set_title(title)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    out_path = figures_dir / "pareto_frontier.png"
    fig.savefig(out_path, dpi=150)
    print(f"saved {out_path}")

    with open(metrics_dir / "elbow.json", "w") as f:
        json.dump({
            "note": ("fit_a is the asymptotic ECE as S->inf, fit_b the 1/S coefficient. "
                     "b close to 0 means ECE does not improve with more MC samples at all "
                     "-- this is what we observe at every dropout rate tested. "
                     "elbow_S/elbow_latency_ms from find_elbow_point() are NOT computed here "
                     "since they require real latency_profile.json (README §6, pending RunPod)."),
            "have_real_latency": have_latency,
            "fits": elbow_fits,
        }, f, indent=2)
    print(f"saved {metrics_dir / 'elbow.json'}")


if __name__ == "__main__":
    main()
