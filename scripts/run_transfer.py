"""Cross-field transfer: calibrate on one field plus a few cores of the other.

    PYTHONPATH=. .venv/bin/python scripts/run_transfer.py

For each direction (source -> target field) and each budget k (target sampling
locations, both depths, so 2k cores), the training set is every source core plus
the cores of k random target locations; the test set is the remaining target
cores. Twenty random draws per budget; the score is the R2 over all test
predictions of a draw, and the table reports the median over draws.
Writes experiments/cea_v1/transfer.csv; finished cells are skipped on a rerun.
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score

from pinngnn.benchmark import SITES, Runner
from pinngnn.config import CFG, TARGET_COLS
from pinngnn.data import load_dataset


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--budgets", nargs="+", type=int, default=[2, 4, 6])
    ap.add_argument("--methods", nargs="+", default=["PINN-GNN", "w/o physics loss", "GPR", "RF", "TabPFN"])
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--source", choices=list(SITES), default=None, help="run one direction only")
    ap.add_argument("--out", default="experiments/cea_v1/transfer.csv")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    torch.set_num_threads(3)

    ds = load_dataset(CFG.data_dir)
    run = Runner(ds, CFG)
    loc = np.unique(ds.xy, axis=0, return_inverse=True)[1].ravel()       # sampling location id per core
    out = Path(args.out)
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {(r["method"], r["source"], r["k"]) for r in rows}
    for src, tgt in (SITES, SITES[::-1]):
        if args.source and src != args.source:
            continue
        source = np.where(run.site == src)[0]
        target_locs = np.unique(loc[run.site == tgt])
        for k in args.budgets:
            for name in args.methods:
                if (name, src, k) in done:
                    continue
                scores = []
                for d in range(args.draws):
                    cal = np.random.default_rng(d).choice(target_locs, k, replace=False)
                    in_cal = np.isin(loc, cal) & (run.site == tgt)
                    tr = np.sort(np.concatenate([source, np.where(in_cal)[0]]))
                    te = np.where((run.site == tgt) & ~in_cal)[0]
                    P = run(name, tr, te)
                    scores.append([r2_score(run.Y[te, j], P[:, j]) for j in range(len(TARGET_COLS))])
                med = np.median(scores, 0)
                rows.append({"method": name, "source": src, "target": tgt, "k": k,
                             **dict(zip(TARGET_COLS, med)), "mean": med.mean()})
                print(f"{src[:5]}->{tgt[:5]} k={k} {name:20s} mean {med.mean():+.3f}  "
                      + " ".join(f"{v:+.2f}" for v in med), flush=True)
                pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
