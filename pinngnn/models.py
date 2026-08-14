"""
models.py — local MLP pathway, spatial GCN pathway, and the fused PINN-GNN.

Architecture (paper Sec. 3.3-3.5):

    x in R^24 ──► local MLP  ─┐
                              ├─► concat ─► linear head ─► y_hat in R^5
    x, A_norm ─► 2-layer GCN ─┘

The GCN aggregates features over a k-NN graph of sampling coordinates. The
physics-consistency loss (pinngnn.physics) is added on top during training, so
the whole thing is a physics-informed GNN trained end-to-end.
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


def append_test_node(xy_train: np.ndarray, xy_test: np.ndarray,
                     k: int = 5, max_dist: float = 200.0) -> torch.Tensor:
    """
    Build the (n+1, n+1) normalised adjacency for inference of a single held-out
    node: the test node (last index) is connected to its k nearest *training*
    neighbours; training-training edges are kept. The test node's label is never
    used, so consuming neighbour *features* here is leakage-free.
    """
    xy = np.vstack([xy_train, xy_test.reshape(1, -1)])
    n = len(xy)
    d = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    A = np.eye(n, dtype=np.float32)
    # training-training edges
    for i in range(n - 1):
        row = d[i, :n - 1].copy()
        row[i] = np.inf
        for j in np.argsort(row)[:k]:
            if d[i, j] <= max_dist:
                A[i, j] = A[j, i] = 1.0
    # test -> nearest training neighbours (directed in; symmetric for GCN)
    t = n - 1
    row = d[t, :n - 1].copy()
    for j in np.argsort(row)[:k]:
        if d[t, j] <= max_dist:
            A[t, j] = A[j, t] = 1.0
    deg = A.sum(1)
    dinv = np.where(deg > 0, deg ** -0.5, 0.0)
    A = dinv[:, None] * A * dinv[None, :]
    return torch.tensor(A, dtype=torch.float32)


def append_test_nodes(xy_train: np.ndarray, xy_test: np.ndarray,
                      k: int = 5, max_dist: float = 200.0) -> torch.Tensor:
    """
    Multi-test generalisation of append_test_node: build the
    (n_tr+n_te, n_tr+n_te) normalised adjacency where each appended test node
    (indices n_tr..) connects only to its k nearest *training* neighbours. No
    test-test edges, so held-out labels can never propagate between test nodes.
    """
    n_tr, n_te = len(xy_train), len(xy_test)
    xy = np.vstack([xy_train, xy_test])
    n = n_tr + n_te
    d = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    A = np.eye(n, dtype=np.float32)
    for i in range(n_tr):                       # train-train edges
        row = d[i, :n_tr].copy(); row[i] = np.inf
        for j in np.argsort(row)[:k]:
            if d[i, j] <= max_dist:
                A[i, j] = A[j, i] = 1.0
    for ti in range(n_tr, n):                   # test -> train edges only
        row = d[ti, :n_tr].copy()
        for j in np.argsort(row)[:k]:
            if d[ti, j] <= max_dist:
                A[ti, j] = A[j, ti] = 1.0
    deg = A.sum(1)
    dinv = np.where(deg > 0, deg ** -0.5, 0.0)
    A = dinv[:, None] * A * dinv[None, :]
    return torch.tensor(A, dtype=torch.float32)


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
    """4-layer MLP encoder (paper Sec. 3.3). Returns a (N, hidden//2) embedding."""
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
    """Local-only physics-informed MLP (no graph). Used for ablation A0-A4."""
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
    `adj` is the (N,N) normalised adjacency for the current node set.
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


class SemiSupPINNGNN(nn.Module):
    """
    Semi-supervised PINN-GNN.

    The GCN operates over a graph of labelled + *unlabeled* transect nodes using
    the 12 standardised EM channels (the only features every node shares), so the
    dense survey provides field-scale spatial context. The local MLP runs on the
    labelled nodes' full 24-d features. For a labelled node the GCN embedding
    (informed by its unlabeled neighbours) is concatenated with its MLP embedding
    before the head. Supervised loss is applied to labelled nodes only.
    """
    def __init__(self, mlp_in: int, gcn_in: int = 12, hidden: int = 192,
                 dropout: float = 0.2, gnn_hidden: int = 64, n_out: int = 5):
        super().__init__()
        self.encoder = LocalMLP(mlp_in, hidden, dropout)
        self.gcn = SpatialGCN(gcn_in, gnn_hidden)
        self.head = nn.Linear(hidden // 2 + gnn_hidden, n_out)
        _xavier(self.head)

    def forward(self, x_full_lab, x_em_all, adj, lab_idx):
        """
        x_full_lab : (n_lab, mlp_in)   full features of labelled nodes
        x_em_all   : (n_all, gcn_in)   EM features of ALL graph nodes
        adj        : (n_all, n_all)    normalised adjacency
        lab_idx    : (n_lab,) long     indices of labelled nodes within the graph
        """
        spatial_all = self.gcn(x_em_all, adj)        # (n_all, gnn_hidden)
        local = self.encoder(x_full_lab)             # (n_lab, hidden//2)
        fused = torch.cat([local, spatial_all[lab_idx]], dim=-1)
        return self.head(fused)                       # (n_lab, 5)


def _xavier(module: nn.Module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
