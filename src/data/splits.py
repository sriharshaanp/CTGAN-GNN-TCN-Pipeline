from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import pandas as pd

@dataclass
class TimeSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

def time_based_split(df: pd.DataFrame, time_col: str, train_frac: float, val_frac: float, test_frac: float) -> TimeSplit:
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-9
    df = df.sort_values(time_col).reset_index(drop=True)
    n = len(df)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train = df.iloc[:n_train].copy()
    val = df.iloc[n_train:n_train+n_val].copy()
    test = df.iloc[n_train+n_val:].copy()
    return TimeSplit(train=train, val=val, test=test)
