"""Quick end-to-end pipeline sanity check on real data (README §3's "verify format" step).

Builds real train/test datasets, reports window counts and class balance, and
trains for a bounded number of steps to confirm the pipeline actually learns
(loss decreases) — NOT a full training run. Full multi-epoch training with
early stopping (to compare F1 against published numbers) belongs on
Kaggle/Colab per the README §8 timeline; this script exists to catch data-
pipeline or model-shape bugs cheaply before committing to that longer run.

Usage:
  python scripts/sanity_check_pipeline.py --config configs/base.yaml --max-steps 300
"""
from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from tslimits.data.fi2010 import build_datasets
from tslimits.models.deeplob import DeepLOB

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--max-steps", type=int, default=300)
    args = parser.parse_args()
    cfg = load_config(args.config)

    raw_dir = ROOT / cfg["data"]["raw_dir"]
    train_paths = sorted(raw_dir.glob("Train*.txt"))
    test_paths = sorted(raw_dir.glob("Test*.txt"))
    print(f"train files: {[p.name for p in train_paths]}")
    print(f"test files:  {[p.name for p in test_paths]}")

    t0 = time.time()
    train_ds, test_ds = build_datasets(
        train_paths, test_paths, window=cfg["data"]["window"], horizon_k=cfg["data"]["horizon_k"]
    )
    print(f"built datasets in {time.time() - t0:.1f}s")
    print(f"train windows: {len(train_ds)}, test windows: {len(test_ds)}")

    train_labels = train_ds.y.numpy()
    test_labels = test_ds.y.numpy()
    print(f"train class balance: {dict(Counter(train_labels.tolist()))}")
    print(f"test class balance:  {dict(Counter(test_labels.tolist()))}")
    majority_class = Counter(test_labels.tolist()).most_common(1)[0][0]
    majority_acc = (test_labels == majority_class).mean()
    print(f"majority-class baseline test accuracy: {majority_acc:.4f} (floor to beat)")

    device = pick_device()
    print(f"device: {device} (note: NOT for latency numbers — README §6 requires dedicated RunPod GPU for those)")

    model = DeepLOB(
        window=cfg["data"]["window"],
        n_features=cfg["data"]["n_features"],
        n_classes=cfg["model"]["n_classes"],
        conv_filters=cfg["model"]["conv_filters"],
        lstm_hidden=cfg["model"]["lstm_hidden"],
        dropout_p=cfg["model"]["dropout_p"],
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True)

    model.train()
    losses = []
    t0 = time.time()
    for step, (x, y) in enumerate(train_loader):
        if step >= args.max_steps:
            break
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if step % 50 == 0:
            print(f"step {step}: loss={loss.item():.4f}")

    elapsed = time.time() - t0
    print(f"\nran {len(losses)} steps in {elapsed:.1f}s ({elapsed / len(losses) * 1000:.1f}ms/step)")
    first_10_avg = sum(losses[:10]) / min(10, len(losses))
    last_10_avg = sum(losses[-10:]) / min(10, len(losses))
    print(f"loss: first-10 avg={first_10_avg:.4f} -> last-10 avg={last_10_avg:.4f}")
    if last_10_avg < first_10_avg:
        print("PASS: loss decreased — pipeline (data -> model -> loss -> backward) is wired correctly.")
    else:
        print("WARNING: loss did not decrease over this short run — investigate before a full training run.")


if __name__ == "__main__":
    main()
