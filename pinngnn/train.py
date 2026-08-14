"""
train.py — leave-one-out cross-validation trainer for PINN and PINN-GNN.

Leakage-free *and* useful GNN (the main correctness fix over the original code):

  * Training: the graph spans the N-1 training nodes only; the held-out node is
    absent, so it can never influence the learned weights.
  * Inference: the held-out node is appended to the graph and connected to its
    k nearest *training* neighbours (pinngnn.models.append_test_node). It thus
    receives genuine spatial context from neighbour *features*; its label is
    never used, so there is no leakage.

The original implementation gave the test node a self-loop-only adjacency,
which made the spatial pathway collapse to a feature-less transform — the GNN
contributed nothing at test time. This version makes it contribute.

The physics-consistency loss is the differentiable Maxwell+Fu operator from
pinngnn.physics (no detached proxy).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut

from .config import Config, TARGET_COLS
from .data import Dataset, COIL_GEOM, HCP_IDX
from .models import PINN, PINNGNN, build_knn_adj, append_test_node, append_test_nodes
from .physics import PhysicsLoss


@dataclass
class _Tensors:
    """Device-resident tensors shared across folds."""
    X: torch.Tensor          # (N, 24) features
    y: torch.Tensor          # (N, 5) standardised targets
    eca_obs: torch.Tensor    # (N, 3)
    coil_s: torch.Tensor     # (N, 3)
    site1: torch.Tensor      # (N,) bool, True=site1
    mean: torch.Tensor       # (5,) target mean
    std: torch.Tensor        # (5,) target scale


# The differentiable physics forward uses complex tensors + ops (logspace,
# trapezoid) that are unsupported on Apple MPS in torch 2.8, so it always runs
# on CPU. The network runs on `cfg.device()` (e.g. MPS); predictions are bridged
# to CPU for the physics residual and the scalar loss is bridged back — autograd
# carries gradients across devices transparently.
PHYS_DEVICE = torch.device("cpu")


def _prepare(ds: Dataset, cfg: Config, feat_cols=None) -> _Tensors:
    dev = cfg.device()
    feat_cols = feat_cols or ds.feat_cols
    on_dev = lambda a: torch.tensor(np.asarray(a, np.float32), device=dev)
    on_cpu = lambda a: torch.tensor(np.asarray(a, np.float32), device=PHYS_DEVICE)
    return _Tensors(
        X=on_dev(ds.df[feat_cols].values),
        y=on_dev(ds.df[TARGET_COLS].values),
        eca_obs=on_cpu(ds.eca_obs),                 # physics tensors stay on CPU
        coil_s=on_cpu(ds.coil_s),
        site1=torch.tensor((ds.df["site"] == "middelkerke").values, device=PHYS_DEVICE),
        mean=on_cpu(ds.scaler_tgt.mean_),
        std=on_cpu(ds.scaler_tgt.scale_),
    )


def _make_phys_loss(cfg: Config) -> PhysicsLoss:
    geom = {s: [COIL_GEOM[s][i] for i in HCP_IDX] for s in COIL_GEOM}  # HCP coils only
    return PhysicsLoss(geom, site1_key="middelkerke", mode=cfg.physics_mode).to(PHYS_DEVICE)


def _train_one(model, X, y, std_cpu, mean_cpu, phys_slice, adj, cfg: Config,
               phys: PhysicsLoss, seed: int):
    """
    Train a single model. `adj` is None for the no-GNN PINN.
    `phys_slice` = (eca_obs, coil_s, site1) for the training rows, on CPU.
    """
    torch.manual_seed(seed)
    dev = X.device
    w = torch.tensor(cfg.target_weights, device=dev)
    params = list(model.parameters())

    # Optional inner-validation checkpoint selection (cfg.select == "val"):
    # hold out val_frac of the *training* rows for this member, fit on the
    # rest, keep the weights with the best validation data loss. The val rows
    # never include the held-out CV test row, so there is no leakage.
    use_val = getattr(cfg, "select", "train") == "val"
    if use_val:
        rng = np.random.default_rng(1000 + seed)
        n = len(X)
        n_val = max(6, int(round(getattr(cfg, "val_frac", 0.12) * n)))
        val_idx = torch.as_tensor(rng.choice(n, size=n_val, replace=False),
                                  device=dev)
        fit_mask = torch.ones(n, dtype=torch.bool, device=dev)
        fit_mask[val_idx] = False
    else:
        fit_mask = torch.ones(len(X), dtype=torch.bool, device=dev)

    # Optional homoscedastic-uncertainty multi-task weighting (Kendall & Gal,
    # CVPR 2018): learn per-target log-variance s_k; weight = exp(-s_k), with a
    # +s_k regulariser. Replaces the hand-set fixed weights.
    use_unc = cfg.mt_weighting == "uncertainty"
    if use_unc:
        log_var = torch.zeros(cfg.n_targets, device=dev, requires_grad=True)
        params = params + [log_var]

    opt = optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sch = optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg.epochs, eta_min=cfg.lr * cfg.eta_min_ratio)

    eca_o, coil_s, site1 = phys_slice
    use_phys = cfg.physics_mode != "off" and cfg.lambda_phys > 0
    best, best_state, patience = float("inf"), None, 0
    for _ in range(cfg.epochs):
        model.train()
        pred = model(X, adj) if adj is not None else model(X)
        se = (pred[fit_mask] - y[fit_mask]) ** 2               # (n_fit, 5)
        if use_unc:
            l_data = torch.mean(torch.exp(-log_var) * se + log_var)
        else:
            l_data = torch.mean(w * se)
        if use_phys:
            # bridge predictions to CPU, run differentiable physics there
            # (all training rows: the physics residual needs no labels)
            pred_raw = pred.to(PHYS_DEVICE) * std_cpu + mean_cpu
            l_phys = phys(pred_raw, eca_o, coil_s, site1)
            loss = l_data + cfg.lambda_phys * l_phys.to(dev)
        else:
            loss = l_data
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sch.step()
        if use_val:
            model.eval()
            with torch.no_grad():
                pv = model(X, adj) if adj is not None else model(X)
                cur = torch.mean(w * (pv[val_idx] - y[val_idx]) ** 2).item()
        else:
            cur = loss.item()
        if cur < best - 1e-7:
            best, best_state, patience = cur, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
            if patience >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model


def run_cv(ds: Dataset, cfg: Config, use_gnn: bool, folds, feat_cols=None,
           label: str = "model", refit_scaler: bool = False, verbose: bool = True):
    """
    Generic cross-validation over arbitrary `folds` (each an (train_idx,
    test_idx) pair). Powers both LOO-CV and leave-one-site-out (LOSO).

    refit_scaler=True refits the target StandardScaler on each fold's training
    rows only — required for honest cross-site transfer, where leaking the test
    site's target mean/variance through global standardisation would flatter R2.
    """
    from sklearn.preprocessing import StandardScaler

    dev = cfg.device()
    feat_cols = feat_cols or ds.feat_cols
    T = _prepare(ds, cfg, feat_cols)
    phys = _make_phys_loss(cfg)
    in_dim = len(feat_cols)
    N = len(ds.df)
    xy = ds.xy
    raw_y = ds.scaler_tgt.inverse_transform(ds.df[TARGET_COLS].values)  # physical units

    true = np.zeros((N, 5)); pred_mean = np.zeros((N, 5)); pred_std = np.zeros((N, 5))
    tested = np.zeros(N, bool)

    if verbose:
        print(f"\n[{label}] {len(folds)} folds  dim={in_dim}  gnn={use_gnn}  "
              f"phys={cfg.physics_mode}  mt={cfg.mt_weighting}  "
              f"lam={cfg.lambda_phys}  M={cfg.n_ensemble}  refit={refit_scaler}")

    for fold, (tr, te) in enumerate(folds):
        tr = np.asarray(tr); te = np.asarray(te)
        tr_t = torch.as_tensor(tr, device=dev)
        tr_cpu = torch.as_tensor(tr, device=PHYS_DEVICE)
        phys_slice = (T.eca_obs[tr_cpu], T.coil_s[tr_cpu], T.site1[tr_cpu])

        if refit_scaler:
            sc = StandardScaler().fit(raw_y[tr])
            mean_cpu = torch.tensor(sc.mean_, dtype=torch.float32, device=PHYS_DEVICE)
            std_cpu = torch.tensor(sc.scale_, dtype=torch.float32, device=PHYS_DEVICE)
            y_tr = torch.tensor((raw_y[tr] - sc.mean_) / sc.scale_,
                                dtype=torch.float32, device=dev)
            inv = sc.inverse_transform
        else:
            sc = ds.scaler_tgt; mean_cpu, std_cpu = T.mean, T.std
            y_tr = T.y[tr_t]; inv = ds.scaler_tgt.inverse_transform

        X_tr = T.X[tr_t]
        adj_tr = build_knn_adj(xy[tr], cfg.gnn_k, cfg.gnn_max_dist).to(dev) if use_gnn else None
        if use_gnn:
            adj_inf = append_test_nodes(xy[tr], xy[te], cfg.gnn_k, cfg.gnn_max_dist).to(dev)
            X_inf = torch.cat([X_tr, T.X[torch.as_tensor(te, device=dev)]], dim=0)
        X_te = T.X[torch.as_tensor(te, device=dev)]

        ens = []
        # cfg.seed offsets the member seeds so independent repetitions of a
        # run are possible (seed=0 reproduces all earlier runs exactly).
        for seed in range(cfg.seed, cfg.seed + cfg.n_ensemble):
            model = (PINNGNN(in_dim, cfg.hidden, cfg.dropout, cfg.gnn_hidden)
                     if use_gnn else PINN(in_dim, cfg.hidden, cfg.dropout)).to(dev)
            model = _train_one(model, X_tr, y_tr, std_cpu, mean_cpu, phys_slice,
                               adj_tr, cfg, phys, seed)
            model.eval()
            with torch.no_grad():
                out = model(X_inf, adj_inf)[len(tr):] if use_gnn else model(X_te)
            ens.append(inv(out.cpu().numpy()))
        ens = np.stack(ens)                              # (M, n_te, 5)
        pred_mean[te] = ens.mean(0); pred_std[te] = ens.std(0)
        true[te] = raw_y[te]; tested[te] = True

        if verbose and (fold + 1) % 10 == 0:
            print(f"  fold {fold+1}/{len(folds)}", flush=True)

    m = tested
    results = {}
    for i, col in enumerate(TARGET_COLS):
        yt, yp = true[m, i], pred_mean[m, i]
        results[col] = {
            "r2": r2_score(yt, yp),
            "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
            "y_true": yt, "y_pred": yp, "y_std": pred_std[m, i],
        }
    if verbose:
        for col in TARGET_COLS:
            print(f"  {col:>6}: R2={results[col]['r2']:+.3f}  RMSE={results[col]['rmse']:.4f}")
    return results


def loso_folds(ds: Dataset):
    """Leave-one-site-out folds: train on one site, test on the other."""
    site = ds.df["site"].values
    sites = list(dict.fromkeys(site))
    folds = []
    for s in sites:
        te = np.where(site == s)[0]
        tr = np.where(site != s)[0]
        folds.append((tr, te))
    return folds, sites


def run_loo(ds: Dataset, cfg: Config, use_gnn: bool, feat_cols=None,
            label: str = "model", verbose: bool = True):
    """Leave-one-out CV (thin wrapper over run_cv)."""
    folds = list(LeaveOneOut().split(np.arange(len(ds.df))))
    return run_cv(ds, cfg, use_gnn, folds, feat_cols=feat_cols,
                  label=label, refit_scaler=False, verbose=verbose)
