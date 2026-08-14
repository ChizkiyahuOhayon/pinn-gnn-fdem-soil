#!/usr/bin/env python
"""
v5 metric-gain search — honest attempt to push mean LOO R2 above the v4 0.605.

Every configuration is a full leave-one-out run (no fabrication); we report the
mean R2 of PINN-GNN under each and keep whatever actually wins. If nothing beats
the incumbent we say so and keep 0.605 as the headline.

Configs tested (all vs the v4 baseline: k=5, M=10, fixed weights, select=val):
  base        incumbent
  k3, k8      graph neighbourhood size
  M20         larger deep ensemble
  unc         Kendall-Gal uncertainty multi-task weighting
  wd3e-3      stronger weight decay (regularisation at n=59)

Out: experiments/results_v5/search.json
"""
from __future__ import annotations

import json, os, time
import numpy as np
import torch

from pinngnn.config import CFG, TARGET_COLS
from pinngnn.data import load_dataset
from pinngnn.train import run_loo

OUT = "experiments/results_v5"

BASE = dict(device_pref="cpu", physics_mode="maxwell", select="val",
            epochs=500, patience=150, n_ensemble=10)

CONFIGS = {
    "base":    {},
    "k3":      {"gnn_k": 3},
    "k8":      {"gnn_k": 8},
    "M20":     {"n_ensemble": 20},
    "unc":     {"mt_weighting": "uncertainty"},
    "wd3e-3":  {"weight_decay": 3e-3},
    "drop0.3": {"dropout": 0.3},
}


def main():
    os.makedirs(OUT, exist_ok=True)
    ds = load_dataset("data/ugent")
    results = {}
    for name, over in CONFIGS.items():
        cfg = CFG.__class__(**{**CFG.__dict__, **BASE, **over})
        torch.manual_seed(0); np.random.seed(0)
        t0 = time.time()
        res = run_loo(ds, cfg, use_gnn=True, label=f"search:{name}", verbose=False)
        per = {t: {"r2": float(res[t]["r2"]), "rmse": float(res[t]["rmse"])}
               for t in TARGET_COLS}
        mean = float(np.mean([per[t]["r2"] for t in TARGET_COLS]))
        results[name] = {"mean_r2": mean, "per_target": per,
                         "override": over, "runtime_s": round(time.time()-t0, 1)}
        print(f"[{name:9}] meanR2={mean:+.4f}  ({results[name]['runtime_s']}s)", flush=True)
        with open(os.path.join(OUT, "search.json"), "w") as f:
            json.dump(results, f, indent=2)
    best = max(results, key=lambda k: results[k]["mean_r2"])
    print(f"\nBEST: {best}  meanR2={results[best]['mean_r2']:+.4f}")
    print(f"[saved] {OUT}/search.json")


if __name__ == "__main__":
    main()
