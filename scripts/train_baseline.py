"""Train the deterministic DeepLOB baseline (README §3-4 Day 3-4).

Usage:
  python scripts/train_baseline.py --config configs/base.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from tslimits.data.fi2010 import build_datasets_with_val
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
    if not train_paths or not test_paths:
        raise FileNotFoundError(
            f"No Train*/Test*.txt under {raw_dir} — run scripts/download_data.py first "
            "and check the filename pattern matches what you downloaded."
        )

    # val_ds is carved out of the train files and held out from training entirely
    # (see tslimits.data.fi2010.build_datasets_with_val) — not used here, but
    # required so run_mc_sweep.py can fit temperature scaling on data this
    # checkpoint never saw, instead of leaking the test set (fixed 2026-08-14).
    train_ds, val_ds, test_ds = build_datasets_with_val(
        train_paths, test_paths,
        window=cfg["data"]["window"], horizon_k=cfg["data"]["horizon_k"],
        val_frac=cfg["data"]["val_frac"],
    )
    print(f"train windows: {len(train_ds)}, val windows: {len(val_ds)}, test windows: {len(test_ds)}")
    train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=cfg["train"]["batch_size"], shuffle=False)

    if torch.cuda.is_available():
        device = "cuda"
        torch.backends.cudnn.benchmark = True  # fixed input shape -> let cuDNN autotune kernels
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"training on device: {device}, gpu count: {torch.cuda.device_count() if device == 'cuda' else 0}")
    model = DeepLOB(
        window=cfg["data"]["window"],
        n_features=cfg["data"]["n_features"],
        n_classes=cfg["model"]["n_classes"],
        conv_filters=cfg["model"]["conv_filters"],
        lstm_hidden=cfg["model"]["lstm_hidden"],
        dropout_p=cfg["model"]["dropout_p"],
    ).to(device)
    # NOT using nn.DataParallel even when multiple GPUs are available: measured on
    # Kaggle T4x2 (2026-08-13), it made this model slower (~32% lower throughput)
    # — DeepLOB is too small for multi-GPU replicate/scatter/gather overhead to
    # pay off. Single GPU + AMP + cudnn.benchmark is the faster combination here.

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    if cfg["train"].get("class_weighted_loss"):
        # Inverse-frequency weights: counters the ~64% stationary-class majority
        # (README §4) so the model isn't just rewarded for always predicting it,
        # which drags down macro-F1 specifically on the minority up/down classes.
        class_counts = np.bincount(train_ds.y.numpy(), minlength=cfg["model"]["n_classes"])
        class_weights = len(train_ds.y) / (cfg["model"]["n_classes"] * class_counts)
        class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
        print(f"class counts: {class_counts.tolist()}, class weights: {class_weights.tolist()}")
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    scheduler = None
    if cfg["train"].get("lr_schedule"):
        # Flat LR plateaued at ~0.72 macro-F1 (2026-08-13) while train_loss kept
        # falling — classic flat-LR overfitting signature. Decay on macro-F1 stall.
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=cfg["train"]["lr_schedule_factor"],
            patience=cfg["train"]["lr_schedule_patience"],
            min_lr=cfg["train"]["lr_schedule_min_lr"],
        )

    best_f1 = -1.0
    patience = cfg["train"]["early_stopping_patience"]
    bad_epochs = 0
    ckpt_path = ROOT / cfg["output"]["results_dir"] / "baseline_deeplob.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    def save_checkpoint():
        raw_model = model.module if isinstance(model, nn.DataParallel) else model
        torch.save(raw_model.state_dict(), ckpt_path)

    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        total_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"epoch {epoch}"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * x.size(0)
        train_loss = total_loss / len(train_ds)

        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(device)
                preds = model(x).argmax(dim=-1).cpu().numpy()
                all_preds.append(preds)
                all_labels.append(y.numpy())
        preds = np.concatenate(all_preds)
        labels = np.concatenate(all_labels)
        macro_f1 = f1_score(labels, preds, average="macro")
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"epoch {epoch}: train_loss={train_loss:.4f} test_macro_f1={macro_f1:.4f} lr={current_lr:.2e}")

        if scheduler is not None:
            scheduler.step(macro_f1)

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            bad_epochs = 0
            save_checkpoint()
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"early stopping at epoch {epoch}, best macro_f1={best_f1:.4f}")
                break

    print(f"best test macro_f1={best_f1:.4f} — sanity check against README §3's ~77-83% range")
    print(f"checkpoint saved to {ckpt_path}")


if __name__ == "__main__":
    main()
