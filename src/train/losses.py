from __future__ import annotations
import torch
import torch.nn.functional as F

def bce_with_logits(logits: torch.Tensor, y: torch.Tensor, pos_weight: float | None = None) -> torch.Tensor:
    if pos_weight is None:
        return F.binary_cross_entropy_with_logits(logits, y.float())
    w = torch.tensor([pos_weight], device=logits.device, dtype=logits.dtype)
    return F.binary_cross_entropy_with_logits(logits, y.float(), pos_weight=w)
