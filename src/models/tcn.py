from __future__ import annotations
from dataclasses import dataclass
from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class TCNConfig:
    channels: List[int]
    kernel_size: int = 3
    dropout: float = 0.2

class TemporalBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int, dilation: int, dropout: float):
        super().__init__()
        pad = (k - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, k, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(out_ch, out_ch, k, padding=pad, dilation=dilation)
        self.dropout = nn.Dropout(dropout)
        self.down = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x):
        # x: [B, C, L]
        y = self.conv1(x)
        y = F.relu(y)
        y = self.dropout(y)
        y = self.conv2(y)
        y = F.relu(y)
        y = self.dropout(y)
        # remove extra padding to keep causality
        # (since we used padding, output length is >= input length)
        y = y[..., :x.shape[-1]]
        res = x if self.down is None else self.down(x)
        return F.relu(y + res)

class TCN(nn.Module):
    def __init__(self, in_dim: int, cfg: TCNConfig):
        super().__init__()
        layers = []
        chs = [in_dim] + list(cfg.channels)
        for i in range(1, len(chs)):
            layers.append(TemporalBlock(chs[i-1], chs[i], cfg.kernel_size, dilation=2**(i-1), dropout=cfg.dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x_seq):
        # x_seq: [B, L, D] -> [B, D, L]
        x = x_seq.transpose(1, 2)
        y = self.net(x)
        # return last step feature: [B, C]
        return y[:, :, -1]
