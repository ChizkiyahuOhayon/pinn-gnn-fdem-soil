#!/usr/bin/env python
"""
E1 — Belgium (UGent) LOO benchmark, v4: expanded baseline zoo + legacy
polynomial baselines + PINN / PINN-GNN under the v3 protocol (select=val,
500 epochs, M=10, lambda=0.01).

Usage: PYTHONPATH=. .venv/bin/python scripts/run_v4_e1_belgium.py
Out:   experiments/results_v4/e1_belgium_loo/{metrics.json, preds_full.npz}
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

from pinngnn.config import CFG, TARGET_COLS
from pinngnn.data import load_dataset
from pinngnn.baselines import run_baselines
from pinngnn.baselines_v4 import evaluate_models, strip_arrays
from pinngnn.train import run_loo

OUT = "experiments/results_v4/e1_belgium_loo"


def main():
    cfg = CFG.__class__(**{**CFG.__dict__,
                           "out_dir": OUT, "device_pref": "cpu",
                           "physics_mode": "maxwell", "select": "val",
                           "epochs": 500, "patience": 150, "n_ensemble": 10})
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    ds = load_dataset(cfg.data_dir)
    X = ds.df[ds.em_cols].values
    Y = ds.scaler_tgt.inverse_transform(ds.df[TARGET_COLS].values)
    idx = np.arange(len(Y))
    splits = [(np.delete(idx, i), np.array([i])) for i in idx]

    print("== sklearn zoo (LOO) ==", flush=True)
    zoo = evaluate_models(X, Y, TARGET_COLS, splits, seed=0)
    print("== legacy polynomial baselines ==", flush=True)
    legacy = run_baselines(ds)
    print("== PINN / PINN-GNN (v3 protocol) ==", flush=True)
    pinn = run_loo(ds, cfg, use_gnn=False, label="PINN")
    pinn_gnn = run_loo(ds, cfg, use_gnn=True, label="PINN-GNN")

    methods = dict(zoo)
    methods.update({k: v for k, v in legacy.items()
                    if k in ("Poly-LS2", "Poly-d2-LT")})
    methods["PINN"] = pinn
    methods["PINN-GNN"] = pinn_gnn

    dump = {}
    for m, res in methods.items():
        dump[m] = {}
        for c in TARGET_COLS:
            if c in res:
                dump[m][c] = {"r2": float(res[c]["r2"]),
                              "rmse": float(res[c]["rmse"])}
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(dump, f, indent=2)

    arrays = {"targets": np.array(TARGET_COLS),
              "site1_mask": (ds.df["site"] == "middelkerke").values}
    for name, res in [("pinn", pinn), ("pinngnn", pinn_gnn)]:
        for c in TARGET_COLS:
            arrays[f"{name}_{c}_true"] = res[c]["y_true"]
            arrays[f"{name}_{c}_pred"] = res[c]["y_pred"]
    np.savez(os.path.join(OUT, "preds_full.npz"), **arrays)

    print("\nmean R2 (LOO, Belgium):")
    for m in dump:
        vals = [dump[m][c]["r2"] for c in dump[m]]
        print(f"  {m:<18} {np.mean(vals):+.3f}")
    print(f"[saved {OUT}/metrics.json]")


if __name__ == "__main__":
    main()
