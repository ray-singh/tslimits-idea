"""MC-sample sweep: accuracy + calibration metrics for each S (README §5).

Also fits and evaluates the temperature-scaling baseline (§5 required
baseline #2), fit on a held-out validation split carved from the train files
(see tslimits.data.fi2010.build_datasets_with_val) — NOT the test set, to
avoid the data leakage flagged and fixed on 2026-08-14. This requires a
checkpoint trained on the train-minus-val split (see train_baseline.py);
running this against a checkpoint trained on the full train set would still
be leaky for calibration purposes, since the model would have seen the "val"
examples during training.

Latency is NOT measured here — see run_latency_profile.py, which must run on
dedicated hardware per README §6.

Usage:
  python scripts/run_mc_sweep.py --config configs/base.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from tslimits.calibration.metrics import calibration_report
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
    # batch=1 is only required for the *latency* protocol (README §6, see
    # run_latency_profile.py) — calibration metrics are batch-size-invariant,
    # so use a large eval batch here purely for wall-clock speed.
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

    all_labels = []
    all_logits = []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            all_logits.append(model(x).cpu())
            all_labels.append(y)
    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)

    results = {}
    for S in cfg["mc_dropout"]["sample_sweep"]:
        probs_list = []
        with torch.no_grad():
            for x, _ in test_loader:
                x = x.to(device)
                probs_list.append(predict(model, x, n_samples=S).cpu())
        probs = torch.cat(probs_list).numpy()
        report = calibration_report(probs, labels.numpy(), n_bins=cfg["calibration"]["ece_bins"])
        acc = float((probs.argmax(axis=1) == labels.numpy()).mean())
        results[f"S={S}"] = {**report, "accuracy": acc}
        print(f"S={S}: {results[f'S={S}']}")

    if cfg["temperature_scaling"]["enabled"]:
        val_labels = []
        val_logits = []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                val_logits.append(model(x).cpu())
                val_labels.append(y)
        val_logits = torch.cat(val_logits)
        val_labels = torch.cat(val_labels)

        scaler = TemperatureScaler()
        T = scaler.fit(
            val_logits,
            val_labels,
            lr=cfg["temperature_scaling"]["lr"],
            max_iter=cfg["temperature_scaling"]["max_iter"],
        )
        # T is fit on val; calibration is *reported* on the held-out test set.
        calibrated_probs = scaler.calibrate_probs(logits).numpy()
        report = calibration_report(
            calibrated_probs, labels.numpy(), n_bins=cfg["calibration"]["ece_bins"]
        )
        acc = float((calibrated_probs.argmax(axis=1) == labels.numpy()).mean())
        results["temperature_scaling"] = {**report, "accuracy": acc, "temperature": T}
        print(f"temperature_scaling (T={T:.3f}, fit on val, reported on test): {results['temperature_scaling']}")

    out_path = ROOT / cfg["output"]["metrics_dir"] / "mc_sweep.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved results to {out_path}")


if __name__ == "__main__":
    main()
