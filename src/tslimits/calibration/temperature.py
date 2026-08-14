"""Post-hoc temperature scaling (Guo et al., 2017) — the near-zero-latency baseline.

Fits a single scalar T on held-out logits/labels by minimizing NLL, then
divides logits by T before softmax. This is the "why not just temperature
scale?" baseline the README (§5, Required baselines) says every reviewer
will ask about.
"""
from __future__ import annotations

import torch
from torch import nn


class TemperatureScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_temperature = nn.Parameter(torch.zeros(1))

    @property
    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temperature)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    def fit(
        self, logits: torch.Tensor, labels: torch.Tensor, lr: float = 0.01, max_iter: int = 50
    ) -> float:
        """Fit T via LBFGS on cross-entropy over a held-out (val) set.

        `logits` and `labels` should come from the deterministic (dropout-off)
        model on a validation split disjoint from the test set used for the
        headline Pareto-frontier numbers.
        """
        logits = logits.detach()
        labels = labels.detach()
        nll_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.log_temperature], lr=lr, max_iter=max_iter)

        def closure():
            optimizer.zero_grad()
            loss = nll_criterion(self.forward(logits), labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        return float(self.temperature.item())

    def calibrate_probs(self, logits: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.softmax(self.forward(logits), dim=-1)
