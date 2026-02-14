from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional
import numpy as np
import pandas as pd

@dataclass
class AssignConfig:
    jitter_seconds: int = 600
    per_entity_time_model: str = "empirical"  # empirical|poisson

def assign_entities_and_time(
    synth_df: pd.DataFrame,
    train_df: pd.DataFrame,
    group_col: str,
    time_col: str,
    seed: int,
    acfg: AssignConfig,
) -> pd.DataFrame:
    """Structure-aligned assignment:
    - sample a real entity id from training fraud entity distribution
    - assign time by sampling inter-arrival times within entity (empirical) and adding jitter
    """
    rng = np.random.default_rng(seed)
    df = synth_df.copy()

    # Build entity distribution from fraud only
    fraud_train = train_df.loc[train_df["isFraud"] == 1].copy() if "isFraud" in train_df.columns else train_df.copy()
    entities = fraud_train[group_col].astype("object").fillna("NA")
    ent_vals = entities.values
    if len(ent_vals) == 0:
        # fallback: sample from all train entities
        ent_vals = train_df[group_col].astype("object").fillna("NA").values

    # Sample entity ids for synthetic rows
    df[group_col] = rng.choice(ent_vals, size=len(df), replace=True)

    # Assign times
    # empirical inter-arrival per entity (seconds)
    if time_col in train_df.columns:
        times = train_df[[group_col, time_col]].copy()
        times[group_col] = times[group_col].astype("object").fillna("NA")
        times[time_col] = times[time_col].astype("int64")
        times = times.sort_values([group_col, time_col])

        inter_by_ent = {}
        for g, sub in times.groupby(group_col):
            t = sub[time_col].values
            if len(t) >= 2:
                inter = np.diff(t)
                inter = inter[inter > 0]
                if len(inter) > 0:
                    inter_by_ent[g] = inter

        # anchor times per entity from existing times
        anchor_by_ent = {g: sub[time_col].values for g, sub in times.groupby(group_col)}

        new_times = []
        for g in df[group_col].values:
            anchors = anchor_by_ent.get(g)
            if anchors is None or len(anchors) == 0:
                # fallback: sample from global times
                base = int(rng.choice(times[time_col].values))
                delta = int(rng.choice(times[time_col].values) - times[time_col].values.min())
            else:
                base = int(rng.choice(anchors))
                if acfg.per_entity_time_model == "poisson":
                    lam = np.mean(inter_by_ent.get(g, np.array([3600], dtype=np.int64)))
                    lam = max(60.0, float(lam))
                    delta = int(rng.poisson(lam=lam))
                else:
                    inter = inter_by_ent.get(g)
                    if inter is None or len(inter) == 0:
                        delta = int(rng.integers(60, 3600))
                    else:
                        delta = int(rng.choice(inter))
            jitter = int(rng.integers(-acfg.jitter_seconds, acfg.jitter_seconds + 1))
            new_times.append(max(0, base + delta + jitter))

        df[time_col] = np.array(new_times, dtype=np.int64)

    return df
