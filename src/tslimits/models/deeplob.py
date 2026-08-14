"""DeepLOB/BDLOB-style backbone (Zhang, Zohren, Roberts).

Layer shapes/kernels checked against the reference PyTorch implementation
(2026-08-13, github.com/Jeonghwan-Cheon/lob-deep-learning, models/deeplob.py)
for the base (conv_filters=32, lstm_hidden=64) size: conv1/conv2 (1x2 stride-2
+ two 4x1 convs each), conv3 (feature-collapsing 1xW conv + two more 4x1
convs), inception (1x1->3x1 / 1x1->5x1 / maxpool->1x1), LSTM(192->64), FC(64->3).
`conv_filters`/`lstm_hidden` are parameterized beyond the reference to serve
the tiny/small/base capacity sweep (README §5, secondary axis) — not
independently verified at those sizes, only that the base preset matches.
Still open: real published-F1 comparison (README §3's sanity check), which
needs actual downloaded data.

Dropout is placed after the conv/inception stack and before the LSTM/FC head
using plain nn.Dropout, so it's off by default under model.eval() (S=0/1
deterministic baseline) and only forced active during MC sampling via
tslimits.inference.mc_dropout.enable_mc_dropout — see that module for why
this is the standard approach rather than a dropout layer hardcoded always-on.
"""
from __future__ import annotations

import torch
from torch import nn

CAPACITY_PRESETS = {
    "tiny": {"conv_filters": 8, "lstm_hidden": 16},
    "small": {"conv_filters": 16, "lstm_hidden": 32},
    "base": {"conv_filters": 32, "lstm_hidden": 64},
}


class InceptionModule(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Conv2d(out_channels, out_channels, kernel_size=(3, 1), padding=(1, 0)),
            nn.LeakyReLU(negative_slope=0.01),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Conv2d(out_channels, out_channels, kernel_size=(5, 1), padding=(2, 0)),
            nn.LeakyReLU(negative_slope=0.01),
        )
        self.branch3 = nn.Sequential(
            nn.MaxPool2d(kernel_size=(3, 1), stride=(1, 1), padding=(1, 0)),
            nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1)),
            nn.LeakyReLU(negative_slope=0.01),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.branch1(x), self.branch2(x), self.branch3(x)], dim=1)


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=(1, 2), stride=(1, 2)),
        nn.LeakyReLU(negative_slope=0.01),
        nn.BatchNorm2d(out_channels),
        nn.Conv2d(out_channels, out_channels, kernel_size=(4, 1)),
        nn.LeakyReLU(negative_slope=0.01),
        nn.BatchNorm2d(out_channels),
        nn.Conv2d(out_channels, out_channels, kernel_size=(4, 1)),
        nn.LeakyReLU(negative_slope=0.01),
        nn.BatchNorm2d(out_channels),
    )


class DeepLOB(nn.Module):
    """CNN + Inception + LSTM backbone with MC-Dropout support.

    Input: (batch, 1, window=100, n_features=40).
    Output: (batch, n_classes) raw logits.
    """

    def __init__(
        self,
        window: int = 100,
        n_features: int = 40,
        n_classes: int = 3,
        conv_filters: int = 32,
        lstm_hidden: int = 64,
        dropout_p: float = 0.2,
    ):
        super().__init__()
        cf = conv_filters

        # Conv blocks collapse the feature axis: n_features -> /2 -> /4 -> 1.
        # (two stride-2 (1,2) convs above, then a (1, n_features//4)-wide conv here.)
        collapse_kernel_width = n_features // 4
        self.conv1 = _conv_block(1, cf)
        self.conv2 = _conv_block(cf, cf)
        self.conv3 = nn.Sequential(
            nn.Conv2d(cf, cf, kernel_size=(1, collapse_kernel_width)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(cf),
            nn.Conv2d(cf, cf, kernel_size=(4, 1)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(cf),
            nn.Conv2d(cf, cf, kernel_size=(4, 1)),
            nn.LeakyReLU(negative_slope=0.01),
            nn.BatchNorm2d(cf),
        )

        self.inception = InceptionModule(cf, cf * 2)
        inception_out_channels = cf * 2 * 3  # 3 branches concatenated

        self.dropout = nn.Dropout(p=dropout_p)
        self.lstm = nn.LSTM(
            input_size=inception_out_channels, hidden_size=lstm_hidden, batch_first=True
        )
        self.fc = nn.Linear(lstm_hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1, window, n_features)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)  # (batch, cf, window', 1)
        x = self.inception(x)  # (batch, cf*6, window', 1)

        x = x.squeeze(-1).permute(0, 2, 1)  # (batch, window', channels)
        x = self.dropout(x)

        _, (h_n, _) = self.lstm(x)
        h_last = h_n[-1]  # (batch, lstm_hidden)
        h_last = self.dropout(h_last)
        return self.fc(h_last)

    @classmethod
    def from_capacity(cls, size: str, **kwargs) -> "DeepLOB":
        preset = CAPACITY_PRESETS[size]
        return cls(**{**preset, **kwargs})
