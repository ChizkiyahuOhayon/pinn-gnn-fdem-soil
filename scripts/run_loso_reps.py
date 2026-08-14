#!/usr/bin/env python
"""
run_loso_reps.py — is the physics-loss transfer effect real under the v3
(validation-selection) protocol, or within LOSO 2-fold noise?

Single LOSO runs gave contradictory directions (M=10/500ep: lam0.01 much
better than lam0; M=5/600ep: worse). This script runs R independent
repetitions (different member-seed banks and inits) of LOSO for each lambda
and reports mean +/- sd, so the physics effect can be stated with error bars.

Output: results_v3/loso_reps.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from pinngnn.config import CFG, TARGET_COLS
from pinngnn.data import load_dataset
from pinngnn.train import run_cv, loso_folds

LAMS = [0.0, 0.01, 0.05, 0.1, 0.3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=".")
    ap.add_argument("--out", default="results_v3")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--ensemble", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=500)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ds = load_dataset(args.data)
    folds, _ = loso_folds(ds)

    results = {f"{s}_lam{l}": [] for s in ("train", "val") for l in LAMS}
    for rep in range(args.reps):
        for select in ("train", "val"):
            for lam in LAMS:
                torch.manual_seed(17 * rep + 3)
                np.random.seed(17 * rep + 3)
                cfg = CFG.__class__(**{**CFG.__dict__,
                                       "device_pref": "cpu",
                                       "physics_mode": "maxwell",
                                       "select": select,
                                       "lambda_phys": lam,
                                       "epochs": args.epochs, "patience": 150,
                                       "n_ensemble": args.ensemble,
                                       "seed": 100 * rep})
                r = run_cv(ds, cfg, use_gnn=False, folds=folds,
                           label=f"rep{rep}_{select}_lam{lam}",
                           refit_scaler=True, verbose=False)
                mean5 = float(np.mean([r[c]["r2"] for c in TARGET_COLS]))
                results[f"{select}_lam{lam}"].append(
                    {"meanR2": mean5,
                     **{c: float(r[c]["r2"]) for c in TARGET_COLS}})
                print(f"rep{rep} {select:<5} lam={lam:<5} "
                      f"LOSO meanR2={mean5:+.3f}", flush=True)

    print("\nSummary (mean +/- sd over reps):")
    for select in ("train", "val"):
        for lam in LAMS:
            v = [x["meanR2"] for x in results[f"{select}_lam{lam}"]]
            print(f"  {select:<5} lam={lam:<5} "
                  f"{np.mean(v):+.3f} +/- {np.std(v):.3f}")

    with open(os.path.join(args.out, "loso_reps.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"[saved {args.out}/loso_reps.json]")


if __name__ == "__main__":
    main()
