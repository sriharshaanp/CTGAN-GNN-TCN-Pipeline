from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass
class StressConfig:
    mask_prob: float = 0.10
    noise_std: float = 0.05
    edge_dropout_p: float = 0.15

def feature_mask(X: np.ndarray, p: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    M = rng.random(X.shape) < p
    X2 = X.copy()
    X2[M] = 0.0
    return X2

def additive_noise(X: np.ndarray, std: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (X + rng.normal(0.0, std, size=X.shape)).astype(np.float32)
