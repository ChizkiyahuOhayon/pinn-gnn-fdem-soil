"""Baseline maps for the qualitative comparison: fit on all 60 cores, predict every sounding.

    PYTHONPATH=. .venv/bin/python scripts/run_fullfield_baselines.py --methods RF GPR TabPFN "LS2 (Mendoza et al.)"

Writes experiments/cea_v1/fullfield_baselines_<field>.npz with one (n, 5) array per
method for the topsoil (10 cm) map.
"""

import argparse
import warnings
from pathlib import Path

import numpy as np

from pinngnn.benchmark import baselines
from pinngnn.config import CFG, TARGET_COLS
from pinngnn.data import load_dataset, survey_features
from pinngnn.train import SITES, strata_of


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--methods", nargs="+", default=["RF", "GPR", "TabPFN", "LS2 (Mendoza et al.)"])
    ap.add_argument("--out", default="experiments/cea_v1")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    ds = load_dataset(CFG.data_dir)
    Y = ds.scaler_tgt.inverse_transform(ds.df[TARGET_COLS].values)
    X_c = ds.df[ds.feat_cols].values
    qp_c = ds.scaler_em.inverse_transform(ds.df[ds.em_cols].values)[:, :6]
    for s in SITES:
        Xs, xy_s, eca_s = survey_features(ds, s, 10.0, CFG.data_dir)
        X = np.vstack([X_c, Xs])
        xy = np.vstack([ds.xy, xy_s])
        strata = np.concatenate([strata_of(ds), np.full(len(Xs), f"{s}10")])
        qp = np.vstack([qp_c, eca_s])                     # survey QP channels are the measured ECa
        tr, te = np.arange(len(X_c)), np.arange(len(X_c), len(X))
        zoo = baselines(qp)
        out = {"x": xy_s[:, 0], "y": xy_s[:, 1]}
        for m in args.methods:
            P = np.zeros((len(te), 5), np.float32)
            for k in range(5):
                yk = np.r_[Y[:, k], np.zeros(len(te))]
                for b in range(0, len(te), 10000):     # TabPFN predicts in chunks
                    sl = te[b:b + 10000]
                    P[b:b + len(sl), k] = zoo[m](X, yk, xy, strata, tr, sl, seed=0)
            out[m] = P
            print(f"{s}: {m} done", flush=True)
        np.savez_compressed(Path(args.out) / f"fullfield_baselines_{s}.npz", **out)


if __name__ == "__main__":
    main()
