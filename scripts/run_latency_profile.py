"""Latency profiling per MC-sample count S (README §6).

Run this ONLY on a dedicated GPU (RunPod/Vast.ai) — see README §6 for why
shared/virtualized Kaggle/Colab GPUs invalidate the sub-millisecond claims.

Usage:
  python scripts/run_latency_profile.py --config configs/base.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from tslimits.inference.mc_dropout import predict
from tslimits.latency.profiler import profile_latency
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

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        print("WARNING: no CUDA device found — latency numbers from CPU are not valid for §6.")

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

    dummy_input = torch.randn(1, 1, cfg["data"]["window"], cfg["data"]["n_features"], device=device)

    results = {}
    for S in cfg["mc_dropout"]["sample_sweep"]:
        stats = profile_latency(
            predict_fn=lambda: predict(model, dummy_input, n_samples=S),
            warmup_passes=cfg["latency"]["warmup_passes"],
            timed_passes=cfg["latency"]["timed_passes"],
            device=device,
        )
        results[f"S={S}"] = stats.to_dict()
        print(f"S={S}: median={stats.median_ms:.3f}ms p95={stats.p95_ms:.3f}ms p99={stats.p99_ms:.3f}ms")

    out_path = ROOT / cfg["output"]["metrics_dir"] / "latency_profile.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved results to {out_path}")


if __name__ == "__main__":
    main()
