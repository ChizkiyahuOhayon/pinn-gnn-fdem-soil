"""Benchmark PINN-GNN and the baselines on the two UGent fields.

    PYTHONPATH=. .venv/bin/python scripts/run_benchmark.py --protocol mendoza
    PYTHONPATH=. .venv/bin/python scripts/run_benchmark.py --protocol loo --methods PINN-GNN TabPFN

Protocols (pinngnn.benchmark): `mendoza` = 100 random 70/30 splits per field and
depth layer, scored by the median per-field test R2 (Mendoza et al., 2025);
`loo` = leave-one-core-out over both fields; `block` = leave-one-spatial-block-out.
Each method writes experiments/cea_v1/<protocol>/<method>.npz holding the test
predictions of every split, so tables and figures are rebuilt without retraining.
Finished methods are skipped on a rerun.
"""

import argparse
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import r2_score

from pinngnn.benchmark import Runner, block_splits, loo_splits, mendoza_splits, per_field_r2
from pinngnn.config import CFG
from pinngnn.data import load_dataset


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--protocol", choices=["mendoza", "loo", "block"], default="mendoza")
    ap.add_argument("--methods", nargs="+", default=None, help="default: all baselines + PINN-GNN")
    ap.add_argument("--lam", type=float, default=None, help="override the physics weight")
    ap.add_argument("--tag", default="", help="suffix for the output file name")
    ap.add_argument("--out", default="experiments/cea_v1")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    torch.set_num_threads(3)

    ds = load_dataset(CFG.data_dir)
    run = Runner(ds, CFG)
    site, depth = run.site, ds.df["depth"].values
    splits = {"mendoza": lambda: mendoza_splits(site, depth),
              "loo": lambda: loo_splits(len(run.Y)),
              "block": lambda: block_splits(run.xy, site)}[args.protocol]()
    overrides = {} if args.lam is None else {"lambda_phys": args.lam}
    out = Path(args.out) / args.protocol
    out.mkdir(parents=True, exist_ok=True)
    for name in args.methods or list(run.zoo) + ["PINN-GNN"]:
        path = out / f"{name.replace(' ', '_').replace('/', '-')}{args.tag}.npz"
        if path.exists():
            print(f"skip {name} (done)")
            continue
        preds = [run(name, tr, te, **overrides) for tr, te in splits]
        test = [te for _, te in splits]
        np.savez(path, pred=np.array(preds, dtype=object), test=np.array(test, dtype=object))
        report(name + args.tag, preds, test, run.Y, site, args.protocol)


def report(name, preds, test, Y, site, protocol):
    if protocol == "mendoza":
        r = [per_field_r2(Y[te], p, site[te]) for p, te in zip(preds, test)]
        med = {s: np.median([x[s] for x in r], 0) for s in r[0]}
        line = " | ".join(f"{s[:5]} " + " ".join(f"{v:+.2f}" for v in m) + f" ({m.mean():+.3f})"
                          for s, m in med.items())
    else:
        P = np.full_like(Y, np.nan)
        for p, te in zip(preds, test):
            P[te] = p
        r2 = [r2_score(Y[:, k], P[:, k]) for k in range(Y.shape[1])]
        line = " ".join(f"{v:+.2f}" for v in r2) + f" ({np.mean(r2):+.3f})"
    print(f"{name:24s} {line}", flush=True)


if __name__ == "__main__":
    main()
