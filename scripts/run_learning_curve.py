"""Data efficiency: accuracy against the number of calibration cores per field.

    PYTHONPATH=. .venv/bin/python scripts/run_learning_curve.py

Uses the first 30 splits of the Mendoza et al. (2025) protocol. In each split the
test cores stay fixed and the training set keeps n random cores of every field x
depth layer (n = 4, 6, 8, 10; 10 is the full training set). Writes
experiments/cea_v1/learning_curve.csv with the median per-field R2 of every
property; finished (method, n) cells are skipped on a rerun.
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pinngnn.benchmark import Runner, mendoza_splits, per_field_r2
from pinngnn.config import CFG, TARGET_COLS
from pinngnn.data import load_dataset


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--budgets", nargs="+", type=int, default=[4, 6, 8, 10])
    ap.add_argument("--methods", nargs="+", default=["PINN-GNN", "LS2 (Mendoza et al.)", "GPR", "RF", "TabPFN"])
    ap.add_argument("--splits", type=int, default=30)
    ap.add_argument("--out", default="experiments/cea_v1/learning_curve.csv")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    torch.set_num_threads(3)

    ds = load_dataset(CFG.data_dir)
    run = Runner(ds, CFG)
    splits = mendoza_splits(run.site, ds.df["depth"].values, n=args.splits)
    out = Path(args.out)
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {(r["method"], r["n"]) for r in rows}
    for n in args.budgets:
        for name in args.methods:
            if (name, n) in done:
                continue
            scores = []
            for i, (tr, te) in enumerate(splits):
                rng = np.random.default_rng(i)
                keep = np.concatenate([rng.choice(tr[run.strata[tr] == g], n, replace=False)
                                       for g in np.unique(run.strata[tr])])
                scores.append(per_field_r2(run.Y[te], run(name, np.sort(keep), te), run.site[te]))
            for s in scores[0]:
                med = np.median([x[s] for x in scores], 0)
                rows.append({"method": name, "n": n, "field": s, **dict(zip(TARGET_COLS, med)),
                             "mean": med.mean()})
                print(f"n={n:2d} {name:22s} {s:12s} mean {med.mean():+.3f}", flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
