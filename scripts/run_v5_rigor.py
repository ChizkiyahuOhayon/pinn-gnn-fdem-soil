#!/usr/bin/env python
"""
v5 rigor suite — defensibility experiments the source study never reported.

  R1  per-site LOO R2 breakdown          (from existing e1 preds, instant)
  R2  spatial block CV (leave-block-out)  honest spatial-autocorrelation test
  R3  learning curve vs training-set size  data-efficiency of the model
  R4  permutation importance by feature group (repeated split)

Out: experiments/results_v5/rigor.json
"""
from __future__ import annotations

import json, os, time
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score

from pinngnn.config import CFG, TARGET_COLS
from pinngnn.data import load_dataset
from pinngnn.train import run_cv, run_loo

OUT = "experiments/results_v5"


def per_site_breakdown():
    d = np.load("experiments/results_v4/e1_belgium_loo/preds_full.npz")
    mask1 = d["site1_mask"].astype(bool)
    out = {}
    for model in ["pinn", "pinngnn"]:
        out[model] = {}
        for site, m in [("middelkerke", mask1), ("proefhoeve", ~mask1)]:
            out[model][site] = {}
            for t in TARGET_COLS:
                yt = d[f"{model}_{t}_true"][m]; yp = d[f"{model}_{t}_pred"][m]
                out[model][site][t] = {"r2": float(r2_score(yt, yp)),
                                       "n": int(m.sum())}
    return out


def spatial_blocks(ds, n_blocks_per_site=4):
    """KMeans spatial blocks within each site; leave-one-block-out folds."""
    xy = ds.xy; site = ds.df["site"].values
    block = np.full(len(xy), -1)
    b = 0
    for s in ["middelkerke", "proefhoeve"]:
        m = site == s
        km = KMeans(n_clusters=n_blocks_per_site, n_init=10, random_state=0)
        lab = km.fit_predict(xy[m])
        block[m] = lab + b
        b += n_blocks_per_site
    folds = []
    for bl in np.unique(block):
        te = np.where(block == bl)[0]
        tr = np.where(block != bl)[0]
        folds.append((tr, te))
    return folds, block


def spatial_cv(ds, cfg):
    folds, block = spatial_blocks(ds)
    res = run_cv(ds, cfg, use_gnn=True, folds=folds, label="spatial-block-CV",
                 refit_scaler=False, verbose=True)
    return {t: {"r2": float(res[t]["r2"]), "rmse": float(res[t]["rmse"])}
            for t in TARGET_COLS}, int(len(folds))


def learning_curve(ds, cfg, fractions=(0.4, 0.6, 0.8, 1.0), reps=3):
    """Random-subset LOO-style: fit on a fraction of the 59, test on the rest."""
    N = len(ds.df); idx = np.arange(N)
    curve = {}
    for f in fractions:
        r2s = []
        for rep in range(reps):
            rng = np.random.default_rng(100 + rep)
            ntr = max(12, int(round(f * N)))
            tr = rng.choice(idx, size=ntr, replace=False)
            te = np.setdiff1d(idx, tr)
            if f >= 1.0:  # full set -> report LOO mean instead
                continue
            res = run_cv(ds, cfg, use_gnn=True, folds=[(tr, te)],
                         label=f"lc f={f} rep={rep}", verbose=False)
            r2s.append(np.mean([res[t]["r2"] for t in TARGET_COLS]))
        if r2s:
            curve[f"{f:.1f}"] = {"mean": float(np.mean(r2s)),
                                 "std": float(np.std(r2s)), "n": ntr}
    return curve


def permutation_importance(ds, cfg, reps=4):
    """Group-wise permutation importance on repeated 70/30 splits."""
    from pinngnn.train import _prepare, _make_phys_loss, _train_one
    from pinngnn.models import PINNGNN, build_knn_adj, append_test_nodes
    groups = {
        "EM-QP (in-phase quad)": [ds.feat_cols.index(c) for c in ds.em_cols if c.endswith("QP")],
        "EM-IP (in-phase)":      [ds.feat_cols.index(c) for c in ds.em_cols if c.endswith("IP")],
        "depth-ratio":           [ds.feat_cols.index(c) for c in ["ratio_QP", "ratio_IP"]],
        "temp-corrected QP":     [ds.feat_cols.index(c) for c in ds.feat_cols if c.endswith("_tc")],
        "context (depth/site)":  [ds.feat_cols.index(c) for c in ds.aux_cols],
    }
    T = _prepare(ds, cfg); phys = _make_phys_loss(cfg)
    inv = ds.scaler_tgt.inverse_transform
    raw_y = ds.scaler_tgt.inverse_transform(ds.df[TARGET_COLS].values)
    xy = ds.xy; N = len(ds.df); in_dim = len(ds.feat_cols)
    imp = {g: [] for g in groups}
    base_scores = []
    for rep in range(reps):
        rng = np.random.default_rng(7 + rep)
        tr = rng.choice(np.arange(N), size=int(0.7 * N), replace=False)
        te = np.setdiff1d(np.arange(N), tr)
        adj_tr = build_knn_adj(xy[tr], cfg.gnn_k, cfg.gnn_max_dist)
        model = PINNGNN(in_dim, cfg.hidden, cfg.dropout, cfg.gnn_hidden)
        phys_slice = (T.eca_obs[torch.as_tensor(tr)], T.coil_s[torch.as_tensor(tr)],
                      T.site1[torch.as_tensor(tr)])
        model = _train_one(model, T.X[torch.as_tensor(tr)], T.y[torch.as_tensor(tr)],
                           T.std, T.mean, phys_slice, adj_tr, cfg, phys, seed=rep)
        model.eval()
        adj_inf = append_test_nodes(xy[tr], xy[te], cfg.gnn_k, cfg.gnn_max_dist)
        X_inf = torch.cat([T.X[torch.as_tensor(tr)], T.X[torch.as_tensor(te)]], 0)
        with torch.no_grad():
            base = inv(model(X_inf, adj_inf)[len(tr):].numpy())
        base_r2 = np.mean([r2_score(raw_y[te][:, i], base[:, i]) for i in range(5)])
        base_scores.append(base_r2)
        for g, cols in groups.items():
            drops = []
            for pseed in range(3):
                rng2 = np.random.default_rng(1000 * rep + pseed)
                Xte = T.X[torch.as_tensor(te)].clone()
                perm = rng2.permutation(len(te))
                Xte[:, cols] = Xte[perm][:, cols]
                X_inf2 = torch.cat([T.X[torch.as_tensor(tr)], Xte], 0)
                with torch.no_grad():
                    pp = inv(model(X_inf2, adj_inf)[len(tr):].numpy())
                pr2 = np.mean([r2_score(raw_y[te][:, i], pp[:, i]) for i in range(5)])
                drops.append(base_r2 - pr2)
            imp[g].append(np.mean(drops))
    return {"base_r2": float(np.mean(base_scores)),
            "importance": {g: {"mean": float(np.mean(v)), "std": float(np.std(v))}
                           for g, v in imp.items()}}


def main():
    os.makedirs(OUT, exist_ok=True)
    cfg = CFG.__class__(**{**CFG.__dict__, "device_pref": "cpu",
                           "physics_mode": "maxwell", "select": "val",
                           "epochs": 400, "patience": 120, "n_ensemble": 5})
    torch.manual_seed(0); np.random.seed(0)
    ds = load_dataset(cfg.data_dir)

    out = {}
    t0 = time.time()
    print("== R1 per-site breakdown =="); out["per_site"] = per_site_breakdown()
    print("== R2 spatial block CV ==")
    out["spatial_cv"], out["spatial_cv"] = None, None
    sc, nb = spatial_cv(ds, cfg); out["spatial_cv"] = {"r2": sc, "n_blocks": nb}
    print("== R3 learning curve ==")
    out["learning_curve"] = learning_curve(ds, cfg)
    print("== R4 permutation importance ==")
    out["perm_importance"] = permutation_importance(ds, cfg)
    out["_meta"] = {"runtime_s": round(time.time() - t0, 1)}
    with open(os.path.join(OUT, "rigor.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"[saved] {OUT}/rigor.json  ({out['_meta']['runtime_s']}s)")


if __name__ == "__main__":
    main()
