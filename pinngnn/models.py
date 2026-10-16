"""
models.py — local MLP pathway, spatial GCN pathway, and the fused PINN-GNN.

Architecture (paper Sec. 3.3-3.5):

    x in R^24 ──► local MLP  ─┐
                              ├─► concat ─► linear head ─► y_hat in R^5
    x, A_norm ─► 2-layer GCN ─┘

The GCN aggregates features over a k-NN graph of the calibration cores; held-out
cores and survey soundings join it through attach_nodes. The physics-consistency
loss (pinngnn.physics) is added during training, so the model is a
physics-informed GNN trained end-to-end.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


# ════════════════════════════════════════════════════════════════════════════
# Graph construction
# ════════════════════════════════════════════════════════════════════════════
def build_knn_adj(xy: np.ndarray, k: int = 5, max_dist: float = 200.0) -> torch.Tensor:
    """
    Symmetrically-normalised adjacency  A_norm = D^{-1/2}(A+I)D^{-1/2}.

    Edge (i,j) included when j is among i's k nearest neighbours and within
    max_dist metres. Self-loops added. Returns a dense (N,N) float tensor.
    """
    n = len(xy)
    if n == 1:
        return torch.ones(1, 1)
    d = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))  # (N,N)
    A = np.eye(n, dtype=np.float32)
    for i in range(n):
        row = d[i].copy()
        row[i] = np.inf
        for j in np.argsort(row)[:k]:
            if d[i, j] <= max_dist:
                A[i, j] = A[j, i] = 1.0
    deg = A.sum(1)
    dinv = np.where(deg > 0, deg ** -0.5, 0.0)
    A = dinv[:, None] * A * dinv[None, :]
    return torch.tensor(A, dtype=torch.float32)


def attach_nodes(adj_train: torch.Tensor, xy_train: np.ndarray, xy_new: np.ndarray,
                 k: int = 5, max_dist: float = 200.0) -> torch.Tensor:
    """
    Propagation operator over [training nodes; new nodes] for inductive inference.

    Training rows keep the training graph exactly, so attaching nodes never changes
    a training node's embedding. Each new node (a held-out core or an unlabelled
    survey sounding) averages itself with its k nearest training nodes within
    max_dist. New nodes never connect to each other, so nothing propagates between
    them. Returned as a sparse COO tensor of shape (n_tr + n_new, n_tr + n_new).
    """
    from scipy.spatial import cKDTree

    n_tr, n_new = len(xy_train), len(xy_new)
    dense = adj_train.to_dense() if adj_train.is_sparse else adj_train
    r, c = torch.nonzero(dense, as_tuple=True)
    rows, cols, vals = [r.numpy()], [c.numpy()], [dense[r, c].numpy()]
    dist, nb = cKDTree(xy_train).query(xy_new, k=min(k, n_tr))
    dist, nb = dist.reshape(n_new, -1), nb.reshape(n_new, -1)
    keep = dist <= max_dist
    deg = keep.sum(1) + 1.0
    new = np.arange(n_tr, n_tr + n_new)
    rows += [new, np.repeat(new, keep.sum(1))]
    cols += [new, nb[keep]]
    vals += [1.0 / deg, np.repeat(1.0 / deg, keep.sum(1))]
    idx = torch.tensor(np.vstack([np.concatenate(rows), np.concatenate(cols)]), dtype=torch.long)
    n = n_tr + n_new
    return torch.sparse_coo_tensor(idx, torch.tensor(np.concatenate(vals), dtype=torch.float32), (n, n)).coalesce()


# ════════════════════════════════════════════════════════════════════════════
# GCN
# ════════════════════════════════════════════════════════════════════════════
class GCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        nn.init.xavier_uniform_(self.lin.weight)

    def forward(self, x, adj):
        # adj may be dense (small point graph) or sparse COO (large semi-sup graph)
        ax = torch.sparse.mm(adj, x) if adj.is_sparse else adj @ x
        return torch.relu(self.lin(ax))


class SpatialGCN(nn.Module):
    """Two GCN layers -> per-node spatial embedding."""
    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.gc1 = GCNLayer(in_dim, hidden)
        self.gc2 = GCNLayer(hidden, hidden)

    def forward(self, x, adj):
        return self.gc2(self.gc1(x, adj), adj)


# ════════════════════════════════════════════════════════════════════════════
# Local MLP
# ════════════════════════════════════════════════════════════════════════════
class LocalMLP(nn.Module):
    """Two hidden layers of width `hidden` -> (N, hidden//2) embedding of one sample (paper Section 4.1)."""
    def __init__(self, in_dim: int, hidden: int = 192, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(),
        )
        _xavier(self)

    def forward(self, x):
        return self.net(x)


# ════════════════════════════════════════════════════════════════════════════
# Fused models
# ════════════════════════════════════════════════════════════════════════════
class PINN(nn.Module):
    """Local pathway only (the "w/o GCN" ablation)."""
    def __init__(self, in_dim: int, hidden: int = 192, dropout: float = 0.2, n_out: int = 5):
        super().__init__()
        self.encoder = LocalMLP(in_dim, hidden, dropout)
        self.head = nn.Linear(hidden // 2, n_out)
        _xavier(self.head)

    def forward(self, x, adj=None):
        return self.head(self.encoder(x))


class PINNGNN(nn.Module):
    """
    Fused PINN-GNN: local MLP embedding ∥ spatial GCN embedding -> linear head.
    `adj` is the propagation operator of the current node set (dense or sparse).
    """
    def __init__(self, in_dim: int, hidden: int = 192, dropout: float = 0.2,
                 gnn_hidden: int = 64, n_out: int = 5):
        super().__init__()
        self.encoder = LocalMLP(in_dim, hidden, dropout)
        self.gcn = SpatialGCN(in_dim, gnn_hidden)
        self.head = nn.Linear(hidden // 2 + gnn_hidden, n_out)
        _xavier(self.head)

    def forward(self, x, adj):
        local = self.encoder(x)          # (N, hidden//2)
        spatial = self.gcn(x, adj)       # (N, gnn_hidden)
        return self.head(torch.cat([local, spatial], dim=-1))


def _xavier(module: nn.Module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
