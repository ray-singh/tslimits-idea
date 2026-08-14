"""Bootstrap CIs on accuracy and ECE across S (README §7).

Confirms whether accuracy really is statistically indistinguishable across
the MC-sample sweep while calibration differs, and whether the ECE gaps
between S=0, S>=1, and temperature scaling are real or within bootstrap
noise. Runs against the dropout_p=0.2 checkpoint (results/baseline_deeplob.pt,
trained on train-minus-val, see the 2026-08-14 data-leakage fix) — inference
only, no training, so this runs fine locally (CPU/MPS).

Usage:
  python scripts/run_bootstrap_ci.py --config configs/base.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from tslimits.calibration.metrics import bootstrap_calibration_report, bootstrap_paired_diff
from tslimits.calibration.temperature import TemperatureScaler
from tslimits.data.fi2010 import build_datasets_with_val
from tslimits.inference.mc_dropout import predict
from tslimits.models.deeplob import DeepLOB

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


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

    n_boot = cfg["analysis"]["bootstrap_n"]
    ci = cfg["analysis"]["bootstrap_ci"]
    n_bins = cfg["calibration"]["ece_bins"]

    all_labels, all_logits = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            all_logits.append(model(x).cpu())
            all_labels.append(y)
    logits = torch.cat(all_logits)
    labels_np = torch.cat(all_labels).numpy()

    results = {}
    probs_by_config = {}
    for S in cfg["mc_dropout"]["sample_sweep"]:
        probs_list = []
        with torch.no_grad():
            for x, _ in test_loader:
                x = x.to(device)
                probs_list.append(predict(model, x, n_samples=S).cpu())
        probs = torch.cat(probs_list).numpy()
        probs_by_config[f"S={S}"] = probs
        report = bootstrap_calibration_report(probs, labels_np, n_bins=n_bins, n_boot=n_boot, ci=ci)
        results[f"S={S}"] = report
        print(f"S={S}: accuracy={report['accuracy']['mean']:.4f} "
              f"[{report['accuracy']['lower']:.4f}, {report['accuracy']['upper']:.4f}] | "
              f"ece={report['ece']['mean']:.4f} [{report['ece']['lower']:.4f}, {report['ece']['upper']:.4f}]")

    val_labels, val_logits = [], []
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            val_logits.append(model(x).cpu())
            val_labels.append(y)
    val_logits = torch.cat(val_logits)
    val_labels = torch.cat(val_labels)

    scaler = TemperatureScaler()
    T = scaler.fit(val_logits, val_labels, lr=cfg["temperature_scaling"]["lr"], max_iter=cfg["temperature_scaling"]["max_iter"])
    calibrated_probs = scaler.calibrate_probs(logits).numpy()
    probs_by_config["temperature_scaling"] = calibrated_probs
    report = bootstrap_calibration_report(calibrated_probs, labels_np, n_bins=n_bins, n_boot=n_boot, ci=ci)
    report["temperature"] = T
    results["temperature_scaling"] = report
    print(f"temperature_scaling (T={T:.3f}): accuracy={report['accuracy']['mean']:.4f} "
          f"[{report['accuracy']['lower']:.4f}, {report['accuracy']['upper']:.4f}] | "
          f"ece={report['ece']['mean']:.4f} [{report['ece']['lower']:.4f}, {report['ece']['upper']:.4f}]")

    # Paired-difference bootstrap vs. S=0 — much more powerful than comparing
    # independent CIs, since S=0 and every other config share the same model
    # and test-set examples (shared sampling noise cancels out of the diff).
    probs_s0 = probs_by_config["S=0"]
    paired = {}
    print("\nPaired bootstrap: ECE(config) - ECE(S=0), same resampled indices for both")
    for name, probs in probs_by_config.items():
        if name == "S=0":
            continue
        diff = bootstrap_paired_diff(probs_s0, probs, labels_np, n_bins=n_bins, n_boot=n_boot, ci=ci)
        paired[name] = diff
        excludes_zero = diff["lower"] > 0 or diff["upper"] < 0
        print(f"  {name} vs S=0: diff={diff['mean']:+.4f} [{diff['lower']:+.4f}, {diff['upper']:+.4f}] "
              f"-> {'significant' if excludes_zero else 'not significant'} at {ci:.0%} CI")
    results["paired_diff_vs_S0"] = paired

    out_path = ROOT / cfg["output"]["metrics_dir"] / "bootstrap_ci.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved {out_path}")


if __name__ == "__main__":
    main()
