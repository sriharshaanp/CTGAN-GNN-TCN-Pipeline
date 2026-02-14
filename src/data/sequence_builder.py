from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

@dataclass
class SequenceData:
    X_seq: np.ndarray  # [Nseq, L, D]
    y: np.ndarray      # [Nseq]
    tx_ids: np.ndarray # [Nseq] id of the *last* transaction in window
    group_ids: np.ndarray # [Nseq] entity id (e.g., card1)

def build_sequences(
    df: pd.DataFrame,
    X: np.ndarray,
    y: np.ndarray,
    group_col: str,
    time_col: str,
    tx_id_col: str,
    window: int = 20,
    stride: int = 1,
    min_len: int = 5,
) -> SequenceData:
    """Build sliding windows per entity sorted by time.
    Each sequence label = label of last transaction in window.
    """
    order = np.argsort(df[time_col].values)
    df = df.iloc[order].reset_index(drop=True)
    X = X[order]
    y = y[order]
    tx_ids = df[tx_id_col].astype("int64").values
    groups = df[group_col].astype("object").fillna("NA").values

    seq_X, seq_y, seq_tx, seq_gid = [], [], [], []
    # group indices
    by = {}
    for i, g in enumerate(groups):
        by.setdefault(g, []).append(i)

    for g, idxs in by.items():
        if len(idxs) < min_len:
            continue
        # sliding
        for end in range(window-1, len(idxs), stride):
            start = end - (window - 1)
            if start < 0:
                continue
            sel = idxs[start:end+1]
            seq_X.append(X[sel])
            seq_y.append(y[sel[-1]])
            seq_tx.append(tx_ids[sel[-1]])
            seq_gid.append(g)

    return SequenceData(
        X_seq=np.stack(seq_X).astype("float32") if seq_X else np.zeros((0, window, X.shape[1]), dtype="float32"),
        y=np.array(seq_y).astype("int64") if seq_y else np.zeros((0,), dtype="int64"),
        tx_ids=np.array(seq_tx).astype("int64") if seq_tx else np.zeros((0,), dtype="int64"),
        group_ids=np.array(seq_gid).astype("object") if seq_gid else np.zeros((0,), dtype="object"),
    )
