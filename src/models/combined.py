from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn as nn

from .tcn import TCN, TCNConfig
from .head import MLPHead, HeadConfig

@dataclass
class CombinedConfig:
    tcn: TCNConfig
    head: HeadConfig

class TCNClassifier(nn.Module):
    def __init__(self, in_dim: int, cfg: CombinedConfig):
        super().__init__()
        self.tcn = TCN(in_dim=in_dim, cfg=cfg.tcn)
        out_dim = cfg.tcn.channels[-1] if cfg.tcn.channels else in_dim
        self.head = MLPHead(out_dim, cfg.head)

    def forward(self, x_seq):
        h = self.tcn(x_seq)
        logits = self.head(h)
        return logits
