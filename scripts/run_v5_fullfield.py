#!/usr/bin/env python
"""
v5 full-field inference — the data-squeeze figure.

Mendoza et al. (2025) only ever mapped water content. We train the PINN-GNN on
all 59 soil-EM pairs and predict ALL FIVE soil properties (+ a deep-ensemble
predictive spread) wall-to-wall on the full DUALEM survey grids of both sites
(~30k and ~27k soundings). Topsoil (10 cm) representation is used for the maps.

Out: experiments/results_v5/fullfield_{middelkerke,proefhoeve}.npz
     arrays: x, y, mean_<t> (5), std_<t> (5)   in physical units
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import torch

from pinngnn.config import CFG, TARGET_COLS
from pinngnn.data import (load_dataset, COIL_QP_421S, COIL_IP_421S,
                          COIL_QP_21HS, COIL_IP_21HS, GENERIC_QP, GENERIC_IP,
                          COIL_GEOM, HCP_IDX)
from pinngnn import physics
from pinngnn.models import PINNGNN, build_knn_adj, append_test_nodes
from pinngnn.train import _prepare, _make_phys_loss, _train_one
from sklearn.preprocessing import StandardScaler

OUT = "experiments/results_v5"
PHYS_DEVICE = torch.device("cpu")
SITES = {
    "middelkerke": ("data/ugent/middelkerke_421S_raw.csv", COIL_QP_421S, COIL_IP_421S),
    "proefhoeve":  ("data/ugent/proefhoeve_21HS_raw.csv",  COIL_QP_21HS, COIL_IP_21HS),
}


def build_phys_scaler(ds):
    """Recover the RAW physics-feature scaler that data.py fit but did not save,
    by inverting the stored EM standardisation on the 59 matched samples."""
    em_raw = pd.DataFrame(ds.scaler_em.inverse_transform(ds.df[ds.em_cols]),
                          columns=ds.em_cols)
    temp = ds.df["temp"].values if "temp" in ds.df else np.full(len(ds.df), 25.0)
    tc = 1.0 / (1.0 + 0.02 * (temp - 25.0))
    phys = pd.DataFrame(index=em_raw.index)
    phys["ratio_QP"] = em_raw["C5_QP"] / (em_raw["C1_QP"].abs() + 1e-6)
    phys["ratio_IP"] = em_raw["C5_IP"] / (em_raw["C1_IP"].abs() + 1e-6)
    for c in GENERIC_QP:
        phys[c + "_tc"] = em_raw[c] * tc
    sc = StandardScaler().fit(phys[ds.phys_cols].values)
    return sc


def grid_features(site, csv, qp_cols, ip_cols, ds, phys_sc, depth_cm=10.0):
    """Full feature matrix (standardised, 24-d) for every survey sounding."""
    em = pd.read_csv(csv)
    ren = dict(zip(qp_cols + ip_cols, GENERIC_QP + GENERIC_IP))
    em = em.rename(columns=ren)
    em = em.dropna(subset=GENERIC_QP + GENERIC_IP).reset_index(drop=True)
    xy = em[["x", "y"]].values.astype(np.float64)

    # raw engineered physics features (temp assumed field-standard 25 C -> tc=1)
    phys = pd.DataFrame(index=em.index)
    phys["ratio_QP"] = em["C5_QP"] / (em["C1_QP"].abs() + 1e-6)
    phys["ratio_IP"] = em["C5_IP"] / (em["C1_IP"].abs() + 1e-6)
    for c in GENERIC_QP:
        phys[c + "_tc"] = em[c]

    em_std = ds.scaler_em.transform(em[ds.em_cols].values)
    phys_std = phys_sc.transform(phys[ds.phys_cols].values)
    # aux: depth_bin, depth_cont, site_flag, temp_norm
    site_flag = 1.0 if site == "middelkerke" else 0.0
    aux = np.column_stack([
        np.full(len(em), 1.0 if depth_cm > 15 else 0.0),
        np.full(len(em), depth_cm / 50.0),
        np.full(len(em), site_flag),
        np.zeros(len(em)),
    ]).astype(np.float32)
    X = np.hstack([em_std, phys_std, aux]).astype(np.float32)
    return X, xy


def main():
    os.makedirs(OUT, exist_ok=True)
    cfg = CFG.__class__(**{**CFG.__dict__, "device_pref": "cpu",
                           "physics_mode": "maxwell", "select": "val",
                           "epochs": 500, "patience": 150, "n_ensemble": 10})
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)

    ds = load_dataset(cfg.data_dir)
    phys_sc = build_phys_scaler(ds)
    T = _prepare(ds, cfg)
    phys = _make_phys_loss(cfg)
    xy_tr = ds.xy
    in_dim = len(ds.feat_cols)
    std_cpu, mean_cpu = T.mean, T.std
    phys_slice = (T.eca_obs, T.coil_s, T.site1)
    adj_tr = build_knn_adj(xy_tr, cfg.gnn_k, cfg.gnn_max_dist)

    # ---- train the deep ensemble once on all 59 samples ----
    print("== training ensemble on all 59 samples ==", flush=True)
    members = []
    for seed in range(cfg.n_ensemble):
        m = PINNGNN(in_dim, cfg.hidden, cfg.dropout, cfg.gnn_hidden)
        m = _train_one(m, T.X, T.y, std_cpu, mean_cpu, phys_slice, adj_tr,
                       cfg, phys, seed)
        m.eval()
        members.append(m)
        print(f"  member {seed+1}/{cfg.n_ensemble}", flush=True)

    inv = ds.scaler_tgt.inverse_transform

    for site, (csv, qp, ip) in SITES.items():
        X, xy = grid_features(site, csv, qp, ip, ds, phys_sc)
        n = len(X)
        print(f"== {site}: predicting {n} soundings ==", flush=True)
        Xt = torch.tensor(X)
        Xtr_t = T.X
        preds = np.zeros((cfg.n_ensemble, n, 5), np.float32)
        B = 1024
        for mi, model in enumerate(members):
            for s in range(0, n, B):
                e = min(s + B, n)
                xy_te = xy[s:e]
                adj_inf = append_test_nodes(xy_tr, xy_te, cfg.gnn_k, cfg.gnn_max_dist)
                X_inf = torch.cat([Xtr_t, Xt[s:e]], dim=0)
                with torch.no_grad():
                    out = model(X_inf, adj_inf)[len(xy_tr):]
                preds[mi, s:e] = inv(out.cpu().numpy())
            print(f"    member {mi+1} done", flush=True)
        mean = preds.mean(0); std = preds.std(0)
        arrays = {"x": xy[:, 0], "y": xy[:, 1]}
        for i, t in enumerate(TARGET_COLS):
            arrays[f"mean_{t}"] = mean[:, i]
            arrays[f"std_{t}"] = std[:, i]
        np.savez(os.path.join(OUT, f"fullfield_{site}.npz"), **arrays)
        print(f"[saved] {OUT}/fullfield_{site}.npz  ({n} pts)")


if __name__ == "__main__":
    main()
