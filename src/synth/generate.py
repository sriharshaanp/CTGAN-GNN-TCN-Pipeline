from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import pandas as pd

from .ctgan_train import load_ctgan
from .filters import ValidityConfig, apply_validity_filters, apply_motif_filter
from .assign import AssignConfig, assign_entities_and_time

@dataclass
class MotifConfig:
    key_pairs: List[Tuple[str, str]]
    min_pair_count: int = 15

def generate_filtered_assigned_fraud(
    model_path: str,
    train_df: pd.DataFrame,
    n_samples: int,
    label_col: str,
    condition_cols: List[str],
    amount_col: str,
    group_col: str,
    time_col: str,
    cat_keep: Dict[str, set],
    vcfg: ValidityConfig,
    mcfg: MotifConfig,
    acfg: AssignConfig,
    seed: int,
) -> pd.DataFrame:
    synth = load_ctgan(model_path)

    # Create conditional sampling rows (simple: sample contexts from real fraud contexts)
    fraud = train_df.loc[train_df[label_col] == 1].copy()
    if len(fraud) == 0:
        raise ValueError("No fraud rows in training split; cannot generate fraud samples.")

    ctx = fraud[condition_cols].copy()
    ctx = ctx.sample(n=min(n_samples, len(ctx)), replace=True, random_state=seed).reset_index(drop=True)

    # SDV conditional sampling uses "conditions" dict per row; we batch by sampling without per-row conditions:
    # workaround: sample unconditional then overwrite ctx cols, then filter. (Practical + reproducible)
    gen = synth.sample(num_rows=n_samples)
    for c in condition_cols:
        if c in gen.columns and c in ctx.columns:
            gen[c] = ctx[c].values[:len(gen)]

    # Force label
    gen[label_col] = 1

    # Validity + motif filters
    gen = apply_validity_filters(gen, train_df=train_df, amount_col=amount_col, cat_keep=cat_keep, vcfg=vcfg)
    gen = apply_motif_filter(gen, train_df=train_df, key_pairs=mcfg.key_pairs, min_pair_count=mcfg.min_pair_count)

    # Structure-aligned entity/time assignment
    gen = assign_entities_and_time(gen, train_df=train_df, group_col=group_col, time_col=time_col, seed=seed, acfg=acfg)

    return gen.reset_index(drop=True)
