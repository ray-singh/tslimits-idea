"""MC-Dropout inference: S stochastic forward passes, averaged into a predictive distribution.

S=0 in the sweep (README §5) means the plain deterministic pass — model
stays in eval() with dropout off. S>=1 means dropout is forced active for
each of the S passes even though the rest of the model (BatchNorm, etc.)
stays in eval() mode; this is the standard MC-Dropout inference pattern.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn


@contextmanager
def enable_mc_dropout(model: nn.Module):
    """Force only nn.Dropout submodules into train() mode, everything else stays eval()."""
    dropout_modules = [m for m in model.modules() if isinstance(m, nn.Dropout)]
    try:
        for m in dropout_modules:
            m.train()
        yield model
    finally:
        for m in dropout_modules:
            m.eval()


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor, n_samples: int) -> torch.Tensor:
    """Run n_samples stochastic passes and return the mean predictive distribution.

    n_samples == 0 is the deterministic baseline: single pass, dropout off.
    Returns probs of shape (batch, n_classes).
    """
    model.eval()
    if n_samples <= 0:
        logits = model(x)
        return torch.softmax(logits, dim=-1)

    with enable_mc_dropout(model):
        probs_sum = None
        for _ in range(n_samples):
            logits = model(x)
            probs = torch.softmax(logits, dim=-1)
            probs_sum = probs if probs_sum is None else probs_sum + probs
    return probs_sum / n_samples


@torch.no_grad()
def predict_with_samples(
    model: nn.Module, x: torch.Tensor, n_samples: int
) -> torch.Tensor:
    """Like `predict`, but returns all S per-pass distributions, shape (S, batch, n_classes).

    Useful for predictive-variance / epistemic-uncertainty analysis beyond the mean.
    """
    model.eval()
    if n_samples <= 0:
        logits = model(x)
        return torch.softmax(logits, dim=-1).unsqueeze(0)

    with enable_mc_dropout(model):
        samples = []
        for _ in range(n_samples):
            logits = model(x)
            samples.append(torch.softmax(logits, dim=-1))
    return torch.stack(samples, dim=0)
