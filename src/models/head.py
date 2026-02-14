from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class HeadConfig:
    hidden_dim: int = 128
    dropout: float = 0.2

class MLPHead(nn.Module):
    def __init__(self, in_dim: int, cfg: HeadConfig):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, cfg.hidden_dim)
        self.fc2 = nn.Linear(cfg.hidden_dim, 1)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        x = self.drop(F.relu(self.fc1(x)))
        return self.fc2(x).squeeze(-1)
