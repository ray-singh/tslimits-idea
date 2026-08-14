"""Reliability diagrams at representative S values (README §7).

Loads the trained dropout_p=0.2 checkpoint (results/baseline_deeplob.pt) and
the local test set, computes per-bin (confidence, accuracy) data for a few
representative points along the sweep, and plots them side by side against
the temperature-scaled baseline. This is run locally (not Kaggle/RunPod)
since it only needs a handful of forward passes over the test set, not
timing-sensitive latency measurement.

Usage:
  python scripts/plot_reliability.py --config configs/base.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from tslimits.calibration.metrics import reliability_diagram_data
from tslimits.calibration.temperature import TemperatureScaler
from tslimits.data.fi2010 import build_datasets_with_val
from tslimits.inference.mc_dropout import predict
from tslimits.models.deeplob import DeepLOB

ROOT = Path(__file__).resolve().parents[1]
REPRESENTATIVE_S = [0, 8, 32]


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def plot_reliability_panel(ax, bins: dict, title: str) -> None:
    centers = (bins["bin_edges"][:-1] + bins["bin_edges"][1:]) / 2
    counts = bins["bin_count"]
    has_data = counts > 0

    ax.bar(centers[has_data], bins["bin_accuracy"][has_data], width=1 / len(centers),
           edgecolor="black", alpha=0.7, label="accuracy")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="perfect calibration")
    ax.scatter(bins["bin_confidence"][has_data], bins["bin_accuracy"][has_data],
                color="red", s=15, zorder=5, label="bin (conf, acc)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    raw_dir = ROOT / cfg["data"]["raw_dir"]
    train_paths = sorted(raw_dir.glob("Train*.txt"))
    test_paths = sorted(raw_dir.glob("Test*.txt"))
    _, val_ds, test_ds = build_datasets_with_val(
        train_paths, test_paths,
        window=cfg["data"]["window"], horizon_k=cfg["data"]["horizon_k"],
        val_frac=cfg["data"]["val_frac"],
    )
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    if torch.cuda.is_available():
        device = "cuda"
        torch.backends.cudnn.benchmark = True
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"device: {device}")

    model = DeepLOB(
        window=cfg["data"]["window"],
        n_features=cfg["data"]["n_features"],
        n_classes=cfg["model"]["n_classes"],
        conv_filters=cfg["model"]["conv_filters"],
        lstm_hidden=cfg["model"]["lstm_hidden"],
        dropout_p=cfg["model"]["dropout_p"],
    ).to(device)
    ckpt_path = ROOT / cfg["output"]["results_dir"] / "baseline_deeplob.pt"
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    all_labels, all_logits = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            all_logits.append(model(x).cpu())
            all_labels.append(y)
    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    labels_np = labels.numpy()

    n_bins = cfg["calibration"]["ece_bins"]
    panels = []
    for S in REPRESENTATIVE_S:
        probs_list = []
        with torch.no_grad():
            for x, _ in test_loader:
                x = x.to(device)
                probs_list.append(predict(model, x, n_samples=S).cpu())
        probs = torch.cat(probs_list).numpy()
        bins = reliability_diagram_data(probs, labels_np, n_bins=n_bins)
        panels.append((f"S={S} (dropout_p={cfg['model']['dropout_p']})", bins))
        print(f"S={S}: computed reliability bins")

    val_labels, val_logits = [], []
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            val_logits.append(model(x).cpu())
            val_labels.append(y)
    val_logits = torch.cat(val_logits)
    val_labels = torch.cat(val_labels)

    scaler = TemperatureScaler()
    T = scaler.fit(
        val_logits, val_labels,
        lr=cfg["temperature_scaling"]["lr"],
        max_iter=cfg["temperature_scaling"]["max_iter"],
    )
    # T fit on val; reliability bins reported on the held-out test set.
    calibrated_probs = scaler.calibrate_probs(logits).numpy()
    temp_bins = reliability_diagram_data(calibrated_probs, labels_np, n_bins=n_bins)
    panels.append((f"Temperature scaling (T={T:.3f})", temp_bins))
    print(f"temperature_scaling: computed reliability bins (T={T:.3f})")

    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 4.5))
    for ax, (title, bins) in zip(axes, panels):
        plot_reliability_panel(ax, bins, title)
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Reliability diagrams: MC-Dropout (S=0/8/32) vs. temperature scaling")
    fig.tight_layout()

    figures_dir = ROOT / cfg["output"]["figures_dir"]
    figures_dir.mkdir(parents=True, exist_ok=True)
    out_path = figures_dir / "reliability_diagrams.png"
    fig.savefig(out_path, dpi=150)
    print(f"saved {out_path}")

    metrics_dir = ROOT / cfg["output"]["metrics_dir"]
    metrics_dir.mkdir(parents=True, exist_ok=True)
    serializable = {
        title: {k: v.tolist() for k, v in bins.items()} for title, bins in panels
    }
    with open(metrics_dir / "reliability_bins.json", "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"saved {metrics_dir / 'reliability_bins.json'}")


if __name__ == "__main__":
    main()
