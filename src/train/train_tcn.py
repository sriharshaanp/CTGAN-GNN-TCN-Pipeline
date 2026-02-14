from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from ..models.combined import TCNClassifier, CombinedConfig
from ..models.tcn import TCNConfig
from ..models.head import HeadConfig
from ..train.losses import bce_with_logits
from ..eval.metrics import compute_metrics
from ..utils.logging import log, save_json

class SeqDataset(Dataset):
    def __init__(self, X_seq: np.ndarray, y: np.ndarray):
        self.X = X_seq.astype(np.float32)
        self.y = y.astype(np.int64)
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return self.X[i], self.y[i]

@dataclass
class TrainConfig:
    epochs: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256

def train_tcn(
    X_train_seq: np.ndarray,
    y_train: np.ndarray,
    X_val_seq: np.ndarray,
    y_val: np.ndarray,
    out_dir: str | Path,
    device: str,
    tcn_cfg: TCNConfig,
    head_cfg: HeadConfig,
    train_cfg: TrainConfig,
    fpr_points: list[float],
    cal_bins: int,
    seed: int = 42,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    model = TCNClassifier(in_dim=X_train_seq.shape[-1], cfg=CombinedConfig(tcn=tcn_cfg, head=head_cfg)).to(device)

    # class imbalance handling
    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    pos_weight = (neg / max(pos, 1.0))

    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)

    tr_loader = DataLoader(SeqDataset(X_train_seq, y_train), batch_size=train_cfg.batch_size, shuffle=True, drop_last=False)
    va_loader = DataLoader(SeqDataset(X_val_seq, y_val), batch_size=train_cfg.batch_size, shuffle=False, drop_last=False)

    best = -1.0
    best_path = out_dir / "tcn_best.pt"

    for ep in range(1, train_cfg.epochs + 1):
        model.train()
        losses = []
        for xb, yb in tr_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = bce_with_logits(logits, yb, pos_weight=pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses.append(float(loss.detach().cpu().item()))

        # val
        model.eval()
        all_logits, all_y = [], []
        with torch.no_grad():
            for xb, yb in va_loader:
                xb = xb.to(device)
                logits = model(xb).detach().cpu().numpy()
                all_logits.append(logits)
                all_y.append(yb.numpy())
        logits = np.concatenate(all_logits)
        y = np.concatenate(all_y)
        res = compute_metrics(y, logits, fpr_points=fpr_points, n_bins=cal_bins)
        score = res.auprc
        log(f"[TCN] epoch={ep} loss={np.mean(losses):.4f} val_auprc={res.auprc:.4f} val_ece={res.ece:.4f}")
        if score > best:
            best = score
            torch.save({"model": model.state_dict()}, best_path)
            save_json(out_dir / "tcn_best_metrics.json", {
                "epoch": ep,
                "val": {
                    "auprc": res.auprc,
                    "auroc": res.auroc,
                    "ece": res.ece,
                    "brier": res.brier,
                    "recall_at_fpr": res.recall_at_fpr,
                }
            })

    return best_path
