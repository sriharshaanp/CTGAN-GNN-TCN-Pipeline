from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve, brier_score_loss

@dataclass
class EvalResult:
    auprc: float
    auroc: float
    recall_at_fpr: Dict[str, float]
    ece: float
    brier: float

def recall_at_fixed_fpr(y_true: np.ndarray, y_score: np.ndarray, fpr_points: List[float]) -> Dict[str, float]:
    fpr, tpr, thr = roc_curve(y_true, y_score)
    out = {}
    for p in fpr_points:
        # find max TPR where FPR <= p
        mask = fpr <= p
        out[f"recall@{p}fpr"] = float(np.max(tpr[mask])) if np.any(mask) else 0.0
    return out

def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    y_true = y_true.astype(np.float64)
    y_prob = np.clip(y_prob.astype(np.float64), 0, 1)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i+1]
        m = (y_prob >= lo) & (y_prob < hi) if i < n_bins - 1 else (y_prob >= lo) & (y_prob <= hi)
        if not np.any(m):
            continue
        acc = np.mean(y_true[m])
        conf = np.mean(y_prob[m])
        ece += (np.sum(m) / len(y_true)) * abs(acc - conf)
    return float(ece)

def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -50, 50)
    return 1.0 / (1.0 + np.exp(-x))

def compute_metrics(y_true: np.ndarray, logits: np.ndarray, fpr_points: List[float], n_bins: int = 15) -> EvalResult:
    y_true = y_true.astype(np.int64)
    prob = sigmoid(logits.astype(np.float64))
    auprc = float(average_precision_score(y_true, prob))
    auroc = float(roc_auc_score(y_true, prob))
    r = recall_at_fixed_fpr(y_true, prob, fpr_points=fpr_points)
    ece = expected_calibration_error(y_true, prob, n_bins=n_bins)
    brier = float(brier_score_loss(y_true, prob))
    return EvalResult(auprc=auprc, auroc=auroc, recall_at_fpr=r, ece=ece, brier=brier)
