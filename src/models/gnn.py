from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import HeteroConv, SAGEConv, Linear
except Exception as e:
    HeteroConv = None
    SAGEConv = None
    Linear = None

@dataclass
class GNNConfig:
    hidden_dim: int = 128
    out_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.2

class HeteroGraphSAGE(nn.Module):
    """Heterogeneous GraphSAGE over transaction->identifier edges.
    Produces transaction node embeddings.
    """
    def __init__(self, in_dims: Dict[str, int], relations: List[Tuple[str, str, str]], cfg: GNNConfig):
        super().__init__()
        if HeteroConv is None:
            raise ImportError("torch_geometric is not installed. Install PyG to use GNN model.")
        self.cfg = cfg
        self.in_dims = in_dims
        self.relations = relations

        self.feat_proj = nn.ModuleDict()
        for ntype, d in in_dims.items():
            self.feat_proj[ntype] = Linear(d, cfg.hidden_dim)

        self.convs = nn.ModuleList()
        for _ in range(cfg.num_layers):
            conv = HeteroConv(
                {rel: SAGEConv((cfg.hidden_dim, cfg.hidden_dim), cfg.hidden_dim) for rel in relations},
                aggr="mean"
            )
            self.convs.append(conv)

        self.out_proj = Linear(cfg.hidden_dim, cfg.out_dim)

    def forward(self, x_dict, edge_index_dict):
        x = {k: F.relu(self.feat_proj[k](v)) for k, v in x_dict.items()}
        for conv in self.convs:
            x = conv(x, edge_index_dict)
            x = {k: F.dropout(F.relu(v), p=self.cfg.dropout, training=self.training) for k, v in x.items()}
        tx = self.out_proj(x["tx"])
        return tx
