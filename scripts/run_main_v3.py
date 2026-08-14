#!/usr/bin/env python
"""
run_main_v3.py — main LOO comparison under the v3 protocol:
inner-validation checkpoint selection (select=val), 500 epochs, M=10,
physics lambda=0.01. Saves metrics AND per-sample predictions.

Outputs: results_v3/metrics.json, results_v3/preds_full.npz
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from pinngnn.config import CFG, TARGET_COLS
from pinngnn.data import load_dataset
from pinngnn.baselines import run_baselines
from pinngnn.train import run_loo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=".")
    ap.add_argument("--out", default="results_v3")
    args = ap.parse_args()

    cfg = CFG.__class__(**{**CFG.__dict__,
                           "data_dir": args.data, "out_dir": args.out,
                           "device_pref": "cpu", "physics_mode": "maxwell",
                           "select": "val", "epochs": 500, "patience": 150,
                           "n_ensemble": 10})
    os.makedirs(cfg.out_dir, exist_ok=True)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    print(f"v3 protocol: select={cfg.select} val_frac={cfg.val_frac} "
          f"epochs={cfg.epochs} M={cfg.n_ensemble} lam={cfg.lambda_phys}",
          flush=True)

    ds = load_dataset(cfg.data_dir)
    site1_mask = (ds.df["site"] == "middelkerke").values

    pinn = run_loo(ds, cfg, use_gnn=False, label="PINN")
    pinn_gnn = run_loo(ds, cfg, use_gnn=True, label="PINN-GNN")

    methods = {"PINN": pinn, "PINN-GNN": pinn_gnn}
    methods.update(run_baselines(ds))
    order = ["Poly-d1-LT", "Poly-d2-LT", "Poly-d3-LT", "Poly-LS2",
             "RandomForest", "GradientBoosting", "PINN", "PINN-GNN"]
    ordered = {m: methods[m] for m in order if m in methods}

    dump = {m: {c: {"r2": float(r[c]["r2"]), "rmse": float(r[c]["rmse"])}
                for c in TARGET_COLS} for m, r in ordered.items()}
    with open(os.path.join(cfg.out_dir, "metrics.json"), "w") as f:
        json.dump(dump, f, indent=2)

    arrays = {"site1_mask": site1_mask, "targets": np.array(TARGET_COLS)}
    for name, res in [("pinn", pinn), ("pinngnn", pinn_gnn)]:
        for c in TARGET_COLS:
            arrays[f"{name}_{c}_true"] = res[c]["y_true"]
            arrays[f"{name}_{c}_pred"] = res[c]["y_pred"]
            arrays[f"{name}_{c}_std"] = res[c]["y_std"]
    np.savez(os.path.join(cfg.out_dir, "preds_full.npz"), **arrays)

    print("\nmean R2:")
    for m, r in ordered.items():
        vals = [r[c]["r2"] for c in TARGET_COLS]
        print(f"  {m:<18} {np.mean(vals):+.3f}")
    print(f"[saved {cfg.out_dir}/metrics.json + preds_full.npz]")


if __name__ == "__main__":
    main()
