#!/usr/bin/env python
"""
v5 statistical rigor — bootstrap R^2 confidence intervals + uncertainty
calibration (coverage), answering referee concerns R2-M1 and R2-M3.

  CI:  paired bootstrap (5000 resamples of the 59 LOO samples) of R^2 for
       PINN-GNN and Poly-LS2, and of their difference, per target and mean.
  Coverage: empirical coverage of Gaussian predictive intervals from the
       PINN-GNN deep-ensemble std at nominal 50/80/90/95%, per target.

Out: experiments/results_v5/ci.json
"""
from __future__ import annotations

import json, os
import numpy as np
from scipy.stats import norm
from sklearn.metrics import r2_score

from pinngnn.config import CFG, TARGET_COLS
from pinngnn.data import load_dataset
from pinngnn.baselines import run_baselines
from pinngnn.baselines_v4 import evaluate_models
from pinngnn.train import run_loo

OUT = "experiments/results_v5"
NBOOT = 5000
NOMINAL = [0.50, 0.80, 0.90, 0.95]


def r2_boot(yt, yp, idx):
    return r2_score(yt[idx], yp[idx])


def main():
    os.makedirs(OUT, exist_ok=True)
    cfg = CFG.__class__(**{**CFG.__dict__, "device_pref": "cpu",
                           "physics_mode": "maxwell", "select": "val",
                           "epochs": 500, "patience": 150, "n_ensemble": 10})
    import torch
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    ds = load_dataset(cfg.data_dir)
    N = len(ds.df)
    idx = np.arange(N)
    splits = [(np.delete(idx, i), np.array([i])) for i in idx]

    print("== PINN-GNN LOO (mean + ensemble std) ==", flush=True)
    gnn = run_loo(ds, cfg, use_gnn=True, label="PINN-GNN CI", verbose=False)

    print("== baselines (Poly-LS2 + zoo) ==", flush=True)
    X = ds.df[ds.em_cols].values
    Y = ds.scaler_tgt.inverse_transform(ds.df[TARGET_COLS].values)
    legacy = run_baselines(ds)          # has Poly-LS2 with per-sample y_pred
    poly = legacy["Poly-LS2"]

    rng = np.random.default_rng(0)
    boot_idx = [rng.integers(0, N, N) for _ in range(NBOOT)]

    ci = {"r2": {}, "delta_vs_poly": {}, "coverage": {}, "meta":
          {"n": N, "nboot": NBOOT}}
    gnn_means, poly_means, dmeans = [], [], []
    for t in TARGET_COLS:
        yt = gnn[t]["y_true"]; yp = gnn[t]["y_pred"]; ys = gnn[t]["y_std"]
        # align Poly-LS2 preds to same order/true
        pt = poly[t]["y_true"]; pp = poly[t]["y_pred"]
        assert np.allclose(yt, pt), f"target {t} order mismatch"
        g_b = np.array([r2_boot(yt, yp, b) for b in boot_idx])
        p_b = np.array([r2_boot(pt, pp, b) for b in boot_idx])
        d_b = g_b - p_b
        ci["r2"][t] = {"point": float(r2_score(yt, yp)),
                       "lo": float(np.percentile(g_b, 2.5)),
                       "hi": float(np.percentile(g_b, 97.5))}
        ci["delta_vs_poly"][t] = {"point": float(r2_score(yt, yp) - r2_score(pt, pp)),
                                  "lo": float(np.percentile(d_b, 2.5)),
                                  "hi": float(np.percentile(d_b, 97.5)),
                                  "p_gt0": float(np.mean(d_b > 0))}
        # coverage from Gaussian predictive interval
        z = np.abs(yt - yp) / np.maximum(ys, 1e-9)
        cov = {f"{int(nl*100)}": float(np.mean(z <= norm.ppf(0.5 + nl/2)))
               for nl in NOMINAL}
        ci["coverage"][t] = cov
        gnn_means.append(g_b); poly_means.append(p_b); dmeans.append(d_b)

    # mean-over-targets bootstrap
    G = np.mean(gnn_means, axis=0); P = np.mean(poly_means, axis=0); D = G - P
    ci["r2"]["mean"] = {"point": float(np.mean([ci["r2"][t]["point"] for t in TARGET_COLS])),
                        "lo": float(np.percentile(G, 2.5)), "hi": float(np.percentile(G, 97.5))}
    ci["delta_vs_poly"]["mean"] = {"point": float(np.mean([ci["delta_vs_poly"][t]["point"] for t in TARGET_COLS])),
                                   "lo": float(np.percentile(D, 2.5)), "hi": float(np.percentile(D, 97.5)),
                                   "p_gt0": float(np.mean(D > 0))}
    with open(os.path.join(OUT, "ci.json"), "w") as f:
        json.dump(ci, f, indent=2)

    print("\n=== R2 (95% bootstrap CI) and delta vs Poly-LS2 ===")
    for t in TARGET_COLS + ["mean"]:
        r = ci["r2"][t]; dd = ci["delta_vs_poly"][t]
        print(f"  {t:6} R2={r['point']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] "
              f"| dR2={dd['point']:+.3f} [{dd['lo']:+.3f},{dd['hi']:+.3f}] P(>0)={dd['p_gt0']:.2f}")
    print("\n=== coverage (nominal -> empirical) ===")
    for t in TARGET_COLS:
        print(f"  {t:6}", {k: round(v, 2) for k, v in ci["coverage"][t].items()})
    print(f"[saved] {OUT}/ci.json")


if __name__ == "__main__":
    main()
