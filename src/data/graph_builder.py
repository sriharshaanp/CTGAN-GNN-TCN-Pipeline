from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

def build_edge_index_transactions_to_ids(
    df: pd.DataFrame,
    tx_index_col: str,
    entity_cols: List[str],
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict]]:
    """Build edges from transaction nodes -> identifier nodes for each entity column.

    Returns:
      edge_index_by_rel: dict mapping relation name to [2, E] int64 array
      node_maps: dict with transaction id map and per-entity value->node_id maps
    """
    # Map transaction ids to consecutive node ids
    tx_ids = df[tx_index_col].astype("int64").values
    tx_node = {tid: i for i, tid in enumerate(tx_ids)}
    edge_index_by_rel = {}
    node_maps = {"tx_node": tx_node, "entity_nodes": {}}

    for col in entity_cols:
        vals = df[col].astype("object").fillna("NA").values
        # Assign node ids for unique values (separate namespace per column)
        uniq = pd.unique(vals)
        v2n = {v: i for i, v in enumerate(uniq)}
        node_maps["entity_nodes"][col] = v2n

        src = np.array([tx_node[tid] for tid in tx_ids], dtype=np.int64)
        dst = np.array([v2n[v] for v in vals], dtype=np.int64)
        # relation name: tx__to__<col>
        rel = f"tx__to__{col}"
        edge_index_by_rel[rel] = np.stack([src, dst], axis=0)

    return edge_index_by_rel, node_maps

def apply_edge_dropout(edge_index: np.ndarray, p: float, seed: int = 42) -> np.ndarray:
    if p <= 0:
        return edge_index
    rng = np.random.default_rng(seed)
    E = edge_index.shape[1]
    keep = rng.random(E) >= p
    return edge_index[:, keep]
