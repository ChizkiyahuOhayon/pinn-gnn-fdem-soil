#!/usr/bin/env python
"""
E2a — Belgium leave-one-site-out (LOSO) for the expanded sklearn zoo.
Two folds: train Middelkerke -> test Proefhoeve and vice versa.

Out: experiments/results_v4/e2_belgium_loso/baselines.json
"""
from __future__ import annotations

import json
import os

import numpy as np

from pinngnn.config import CFG, TARGET_COLS
from pinngnn.data import load_dataset
from pinngnn.baselines_v4 import evaluate_models, strip_arrays

OUT = "experiments/results_v4/e2_belgium_loso"


def main():
    os.makedirs(OUT, exist_ok=True)
    ds = load_dataset(CFG.data_dir)
    X = ds.df[ds.em_cols].values
    Y = ds.scaler_tgt.inverse_transform(ds.df[TARGET_COLS].values)
    site1 = (ds.df["site"] == "middelkerke").values
    idx = np.arange(len(Y))
    splits = [(idx[site1], idx[~site1]), (idx[~site1], idx[site1])]

    res = evaluate_models(X, Y, TARGET_COLS, splits, seed=0)
    out = {"protocol": "loso", "targets": TARGET_COLS,
           "results": strip_arrays(res)}
    with open(os.path.join(OUT, "baselines.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("mean R2 (LOSO, Belgium):")
    for m, targets in out["results"].items():
        if targets:
            print(f"  {m:<18} {np.mean([t['r2'] for t in targets.values()]):+.3f}")
    print(f"[saved {OUT}/baselines.json]")


if __name__ == "__main__":
    main()
