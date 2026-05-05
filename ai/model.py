"""AlphaZero-style dual-head residual network.

Input  : (B, 18, 8, 8)
Policy : (B, 4096)  – logits over all from→to move combinations
Value  : (B, 1)     – position score in [-1, 1]  (+1 = white winning)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import N_PLANES, POLICY_SIZE

CHANNELS = 64
N_BLOCKS  = 6


class _ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.net(x) + x, inplace=True)


class ChessNet(nn.Module):
    def __init__(self, channels: int = CHANNELS, n_blocks: int = N_BLOCKS):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(N_PLANES, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.tower = nn.Sequential(*[_ResBlock(channels) for _ in range(n_blocks)])

        # Policy head: 2 filters → flatten → 4096 logits
        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, 2, 1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(2 * 64, POLICY_SIZE),
        )

        # Value head: 1 filter → 64 hidden → tanh
        self.value_head = nn.Sequential(
            nn.Conv2d(channels, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor):
        x = self.tower(self.stem(x))
        return self.policy_head(x), self.value_head(x)
