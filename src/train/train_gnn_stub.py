from __future__ import annotations
"""GNN training is implemented as a *transaction-embedding pretrainer*.

Why a stub?
- End-to-end joint GNN+sequence TCN training is doable but heavy for a clean reproducible scaffold.
- This repo trains a hetero-GNN to produce transaction embeddings on the **training graph only**, then
  trains the TCN over sequences of those embeddings.

If you want fully joint training, extend this file to:
- sample ego-graphs around transaction nodes (NeighborLoader)
- assemble transaction windows in-batch
- backprop through both GNN and TCN
"""

from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd

def train_gnn_and_export_embeddings(*args, **kwargs):
    raise NotImplementedError(
        "GNN pretraining/export is left as an extension point. "
        "This scaffold focuses on the CTGAN + filters + assignment + TCN training path."
    )
