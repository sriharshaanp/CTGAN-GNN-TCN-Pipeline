from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

@dataclass
class ValidityConfig:
    max_amt_multiplier: float = 6.0
    non_negative_amt: bool = True

def apply_validity_filters(
    synth_df: pd.DataFrame,
    train_df: pd.DataFrame,
    amount_col: str,
    cat_keep: Dict[str, set],
    vcfg: ValidityConfig,
) -> pd.DataFrame:
    """Basic domain + category membership filters."""
    df = synth_df.copy()
    # Amount constraints
    if amount_col in df.columns:
        amt = df[amount_col].astype("float64").fillna(0.0)
        if vcfg.non_negative_amt:
            df = df.loc[amt >= 0].copy()
        train_amt = train_df[amount_col].astype("float64").fillna(0.0)
        max_allowed = float(train_amt.quantile(0.999)) * float(vcfg.max_amt_multiplier)
        df = df.loc[df[amount_col].astype("float64").fillna(0.0) <= max_allowed].copy()

    # Category membership (keep set built on train)
    for c, keep in cat_keep.items():
        if c in df.columns:
            df[c] = df[c].astype("object").fillna("NA")
            df = df.loc[df[c].isin(keep)].copy()

    return df

def motif_pair_counts(df: pd.DataFrame, pair: Tuple[str, str]) -> pd.Series:
    a, b = pair
    if a not in df.columns or b not in df.columns:
        return pd.Series(dtype="int64")
    key = df[a].astype("object").fillna("NA").astype(str) + "||" + df[b].astype("object").fillna("NA").astype(str)
    return key.value_counts()

def apply_motif_filter(
    synth_df: pd.DataFrame,
    train_df: pd.DataFrame,
    key_pairs: List[Tuple[str, str]],
    min_pair_count: int = 15,
) -> pd.DataFrame:
    """Reject synthetic rows whose key co-occurrence motifs are too rare in training data."""
    df = synth_df.copy()
    # Precompute pair count dicts on train
    pair_dicts = {}
    for a, b in key_pairs:
        vc = motif_pair_counts(train_df, (a, b))
        pair_dicts[(a, b)] = vc.to_dict()

    mask = np.ones(len(df), dtype=bool)
    for (a, b), dct in pair_dicts.items():
        if a not in df.columns or b not in df.columns:
            continue
        key = df[a].astype("object").fillna("NA").astype(str) + "||" + df[b].astype("object").fillna("NA").astype(str)
        cnt = key.map(lambda k: dct.get(k, 0)).astype("int64").values
        mask &= (cnt >= min_pair_count)

    return df.loc[mask].copy()
