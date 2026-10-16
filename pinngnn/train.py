"""
train.py — cross-validation trainer for PINN and PINN-GNN.

One call to run_cv trains a deep ensemble per fold and predicts the held-out
cores. Three things happen inside every fold, all using training data only:

  * Targets are standardised within each field x depth stratum (cfg.target_norm),
    so the data loss weighs the within-field variation a field map must resolve.
  * The data loss is computed on the labelled training cores; the physics loss
    (pinngnn.physics) on unlabelled survey soundings, where the network predicts
    the topsoil and subsoil state and the layered-earth forward must reproduce
    the six measured coil responses.
  * The spatial graph spans the training cores. Held-out cores and soundings are
    attached to their nearest training cores (pinngnn.models.attach_nodes); they
    read neighbour features but never a label, and never change a training
    node's embedding.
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
from .data import Dataset, survey_features
from .models import PINN, PINNGNN, attach_nodes, build_knn_adj
from .physics import PhysicsLoss

SITES = ("middelkerke", "proefhoeve")
DEPTHS = (10.0, 50.0)


@dataclass
class _Colloc:
    """Unlabelled soundings for the physics loss: features at both depths + measured ECa."""
    X: torch.Tensor          # (2m, F): rows [0, m) topsoil, [m, 2m) subsoil
    xy: np.ndarray           # (m, 2)
    eca: torch.Tensor        # (m, 6) measured ECa, mS/m
    site: torch.Tensor       # (m,) site index
    strata: np.ndarray       # (2m,) stratum label of each row


def survey_bank(ds: Dataset, feat_cols, data_dir: str = "data/ugent"):
    """All soundings of both fields, featurised once per dataset (cached on ds)."""
    key = tuple(feat_cols)
    cache = getattr(ds, "_survey_bank", {})
    if key not in cache:
        cols = [ds.feat_cols.index(c) for c in feat_cols]
        bank = {}
        for s in SITES:
            X10, xy, eca = survey_features(ds, s, DEPTHS[0], data_dir)
            X50, _, _ = survey_features(ds, s, DEPTHS[1], data_dir)
            bank[s] = (X10[:, cols], X50[:, cols], xy, eca)
        cache[key] = bank
        ds._survey_bank = cache
    return cache[key]


def _sample_colloc(bank, n_per_site: int, seed: int) -> _Colloc:
    rng = np.random.default_rng(10_000 + seed)
    top, sub, xy, eca, site = [], [], [], [], []
    for k, s in enumerate(SITES):
        X10, X50, sxy, seca = bank[s]
        i = rng.choice(len(sxy), n_per_site, replace=False)
        top.append(X10[i]); sub.append(X50[i]); xy.append(sxy[i]); eca.append(seca[i])
        site.append(np.full(n_per_site, k))
    sites = np.concatenate(site)
    strata = np.concatenate([[f"{SITES[k]}{int(DEPTHS[0])}" for k in sites],
                             [f"{SITES[k]}{int(DEPTHS[1])}" for k in sites]])
    return _Colloc(X=torch.tensor(np.vstack(top + sub)), xy=np.vstack(xy),
                   eca=torch.tensor(np.vstack(eca)), site=torch.tensor(sites), strata=strata)


def make_physics(cfg: Config):
    """The physics loss of a configuration, or None when it is switched off."""
    if cfg.lambda_phys <= 0 or cfg.physics_mode == "off":
        return None
    return PhysicsLoss(layered=cfg.physics_mode == "layered", calibrate=cfg.learn_calibration)


def strata_of(ds: Dataset) -> np.ndarray:
    """Field x depth stratum of every core, e.g. 'middelkerke10'."""
    return np.array([f"{s}{int(d)}" for s, d in zip(ds.df["site"].values, ds.df["depth"].fillna(10).values)])


def _group_stats(y_tr: np.ndarray, g_tr: np.ndarray, g_rows: np.ndarray, mode: str):
    """Target mean/std from the training rows, per group, looked up for `g_rows`.

    mode is 'pooled' (one group), 'site' or 'stratum' (field x depth). A group's
    std is floored at a quarter of the pooled training std so that a stratum with
    near-constant labels does not inflate its standardised targets; a group with
    fewer than two training cores falls back to the pooled statistics.
    """
    mu0, sd0 = y_tr.mean(0), y_tr.std(0) + 1e-9
    mean, std = np.tile(mu0, (len(g_rows), 1)), np.tile(sd0, (len(g_rows), 1))
    if mode == "pooled":
        return mean, std
    if mode == "site":
        g_rows = np.array([g.rstrip("0123456789") for g in g_rows])
        g_tr = np.array([g.rstrip("0123456789") for g in g_tr])
    for g in np.unique(g_rows):
        a = y_tr[g_tr == g]
        if len(a) >= 2:
            k = g_rows == g
            mean[k], std[k] = a.mean(0), np.maximum(a.std(0), 0.25 * sd0)
    return mean, std


def _train_one(model, X, y, adj, col, col_adj, col_mean, col_std, phys, cfg: Config, seed: int):
    """Train one ensemble member; keep the weights with the best inner-validation data loss."""
    torch.manual_seed(seed)
    w = torch.tensor(cfg.target_weights)
    n = len(X)
    rng = np.random.default_rng(1000 + seed)
    val_idx = torch.as_tensor(rng.choice(n, size=max(6, int(round(cfg.val_frac * n))), replace=False))
    fit = torch.ones(n, dtype=torch.bool)
    fit[val_idx] = False

    use_phys = phys is not None
    params = list(model.parameters())
    if use_phys:
        phys.reset_parameters()
        X_all = torch.cat([X, col.X])
    calib = [p for p in phys.parameters() if p.requires_grad] if use_phys else []
    opt = optim.AdamW([{"params": params}] + ([{"params": calib, "weight_decay": 0.0}] if calib else []),
                      lr=cfg.lr, weight_decay=cfg.weight_decay)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * cfg.eta_min_ratio)

    best, best_state, patience = float("inf"), None, 0
    for _ in range(cfg.epochs):
        model.train()
        if use_phys:
            out = model(X_all, col_adj)
            pred, pc = out[:n], out[n:] * col_std + col_mean        # soundings in physical units
            m = len(col.eca)
            loss_phys = phys(pc[:m], pc[m:], col.eca, col.site)
        else:
            pred = model(X, adj)
            loss_phys = torch.zeros(())
        loss = torch.mean(w * (pred[fit] - y[fit]) ** 2) + cfg.lambda_phys * loss_phys
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        sch.step()

        model.eval()
        with torch.no_grad():
            cur = torch.mean(w * (model(X, adj)[val_idx] - y[val_idx]) ** 2).item()
        if cur < best - 1e-7:
            best, patience = cur, 0
            best_state = copy.deepcopy(model.state_dict())
            phys_state = copy.deepcopy(phys.state_dict()) if use_phys else None
        else:
            patience += 1
            if patience >= cfg.patience:
                break
    model.load_state_dict(best_state)
    if use_phys:
        phys.load_state_dict(phys_state)
    return model


def run_cv(ds: Dataset, cfg: Config, use_gnn: bool, folds, feat_cols=None,
           label: str = "model", verbose: bool = True, data_dir: str = "data/ugent"):
    """
    Cross-validation over arbitrary `folds` of (train_idx, test_idx) pairs.

    Returns {target: {r2, rmse, y_true, y_pred, y_std}} over all tested rows (in
    row order), plus "pred"/"std": (N, 5) out-of-fold ensemble mean and spread
    (NaN for rows never tested).
    """
    feat_cols = list(feat_cols or ds.feat_cols)
    X_all = torch.tensor(ds.df[feat_cols].values, dtype=torch.float32)
    raw_y = ds.scaler_tgt.inverse_transform(ds.df[TARGET_COLS].values)          # physical units
    strata = strata_of(ds)
    xy = ds.xy
    phys = make_physics(cfg)
    bank = survey_bank(ds, feat_cols, data_dir) if phys is not None else None
    N = len(raw_y)
    pred_mean, pred_std = np.full((N, 5), np.nan), np.full((N, 5), np.nan)

    if verbose:
        print(f"\n[{label}] {len(folds)} folds  dim={len(feat_cols)}  gnn={use_gnn}  "
              f"phys={phys is not None}  lam={cfg.lambda_phys}  norm={cfg.target_norm}  "
              f"M={cfg.n_ensemble}", flush=True)

    for fold, (tr, te) in enumerate(folds):
        tr, te = np.asarray(tr), np.asarray(te)
        mu_tr, sd_tr = _group_stats(raw_y[tr], strata[tr], strata[tr], cfg.target_norm)
        mu_te, sd_te = _group_stats(raw_y[tr], strata[tr], strata[te], cfg.target_norm)
        y_tr = torch.tensor((raw_y[tr] - mu_tr) / sd_tr, dtype=torch.float32)
        X_tr = X_all[tr]
        adj_tr = build_knn_adj(xy[tr], cfg.gnn_k, cfg.gnn_max_dist) if use_gnn else None
        adj_te = attach_nodes(adj_tr, xy[tr], xy[te], cfg.gnn_k, cfg.gnn_max_dist) if use_gnn else None
        X_te = torch.cat([X_tr, X_all[te]]) if use_gnn else X_all[te]

        ens = []
        for seed in range(cfg.seed, cfg.seed + cfg.n_ensemble):
            col = col_adj = col_mean = col_std = None
            if phys is not None:
                col = _sample_colloc(bank, cfg.n_colloc, seed)
                cm, cs = _group_stats(raw_y[tr], strata[tr], col.strata, cfg.target_norm)
                col_mean, col_std = torch.tensor(cm, dtype=torch.float32), torch.tensor(cs, dtype=torch.float32)
                if use_gnn:
                    col_adj = attach_nodes(adj_tr, xy[tr], np.vstack([col.xy, col.xy]),
                                           cfg.gnn_k, cfg.gnn_max_dist)
            net = (PINNGNN(len(feat_cols), cfg.hidden, cfg.dropout, cfg.gnn_hidden) if use_gnn
                   else PINN(len(feat_cols), cfg.hidden, cfg.dropout))
            net = _train_one(net, X_tr, y_tr, adj_tr, col, col_adj, col_mean, col_std, phys, cfg, seed)
            net.eval()
            with torch.no_grad():
                out = net(X_te, adj_te)[len(tr):] if use_gnn else net(X_te)
            ens.append(out.numpy() * sd_te + mu_te)
        ens = np.stack(ens)
        pred_mean[te], pred_std[te] = ens.mean(0), ens.std(0)
        if verbose and (fold + 1) % 10 == 0:
            print(f"  fold {fold + 1}/{len(folds)}", flush=True)

    m = ~np.isnan(pred_mean[:, 0])
    results = {"pred": pred_mean, "std": pred_std}
    for i, c in enumerate(TARGET_COLS):
        yt, yp = raw_y[m, i], pred_mean[m, i]
        results[c] = {"r2": r2_score(yt, yp), "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
                      "y_true": yt, "y_pred": yp, "y_std": pred_std[m, i]}
    if verbose:
        print("  " + "  ".join(f"{c} {results[c]['r2']:+.3f}" for c in TARGET_COLS), flush=True)
    return results


def run_loo(ds: Dataset, cfg: Config, use_gnn: bool, feat_cols=None, label: str = "model",
            verbose: bool = True):
    """Leave-one-out CV (thin wrapper over run_cv)."""
    folds = list(LeaveOneOut().split(np.arange(len(ds.df))))
    return run_cv(ds, cfg, use_gnn, folds, feat_cols=feat_cols, label=label, verbose=verbose)


def fit_ensemble(ds: Dataset, cfg: Config, use_gnn: bool = True, feat_cols=None,
                 data_dir: str = "data/ugent"):
    """Train the deep ensemble on every core (for maps). Returns a dict consumed by predict()."""
    feat_cols = list(feat_cols or ds.feat_cols)
    X = torch.tensor(ds.df[feat_cols].values, dtype=torch.float32)
    raw_y = ds.scaler_tgt.inverse_transform(ds.df[TARGET_COLS].values)
    strata = strata_of(ds)
    tr = np.arange(len(raw_y))
    mu, sd = _group_stats(raw_y, strata, strata, cfg.target_norm)
    y = torch.tensor((raw_y - mu) / sd, dtype=torch.float32)
    adj = build_knn_adj(ds.xy, cfg.gnn_k, cfg.gnn_max_dist) if use_gnn else None
    phys = make_physics(cfg)
    bank = survey_bank(ds, feat_cols, data_dir) if phys is not None else None
    members = []
    for seed in range(cfg.seed, cfg.seed + cfg.n_ensemble):
        col = col_adj = col_mean = col_std = None
        if phys is not None:
            col = _sample_colloc(bank, cfg.n_colloc, seed)
            cm, cs = _group_stats(raw_y, strata, col.strata, cfg.target_norm)
            col_mean, col_std = torch.tensor(cm, dtype=torch.float32), torch.tensor(cs, dtype=torch.float32)
            if use_gnn:
                col_adj = attach_nodes(adj, ds.xy, np.vstack([col.xy, col.xy]), cfg.gnn_k, cfg.gnn_max_dist)
        net = (PINNGNN(len(feat_cols), cfg.hidden, cfg.dropout, cfg.gnn_hidden) if use_gnn
               else PINN(len(feat_cols), cfg.hidden, cfg.dropout))
        net = _train_one(net, X, y, adj, col, col_adj, col_mean, col_std, phys, cfg, seed).eval()
        members.append((net, copy.deepcopy(phys.state_dict()) if phys is not None else None))
        print(f"  member {seed - cfg.seed + 1}/{cfg.n_ensemble}", flush=True)
    return {"members": members, "X": X, "xy": ds.xy, "adj": adj, "raw_y": raw_y, "strata": strata,
            "cfg": cfg, "use_gnn": use_gnn}


def predict(model: dict, X_new: np.ndarray, xy_new: np.ndarray, strata_new: np.ndarray, batch: int = 8192):
    """Ensemble predictions (M, n, 5) in physical units at new nodes (soundings or cores)."""
    cfg = model["cfg"]
    mu, sd = _group_stats(model["raw_y"], model["strata"], strata_new, cfg.target_norm)
    out = np.zeros((len(model["members"]), len(X_new), 5), np.float32)
    n_tr = len(model["X"])
    for b in range(0, len(X_new), batch):
        sl = slice(b, b + batch)
        Xb = torch.tensor(X_new[sl], dtype=torch.float32)
        if model["use_gnn"]:
            op = attach_nodes(model["adj"], model["xy"], xy_new[sl], cfg.gnn_k, cfg.gnn_max_dist)
            Xb = torch.cat([model["X"], Xb])
        with torch.no_grad():
            for i, (net, _) in enumerate(model["members"]):
                z = net(Xb, op)[n_tr:] if model["use_gnn"] else net(Xb)
                out[i, sl] = z.numpy() * sd[sl] + mu[sl]
    return out
