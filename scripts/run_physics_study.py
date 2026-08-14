#!/usr/bin/env python
"""
run_physics_study.py — does the physics-consistency loss actually help, and
does it help *generalisation*?

This addresses the single biggest credibility gap for a top-tier PINN paper:
in the original ablation the physics loss had ~zero effect (A0 ≈ A1). Here we
(1) sweep its weight lambda_fu over several orders of magnitude, and (2) test
it under two regimes:

    LOO   — leave-one-out CV (interpolation; the easy regime)
    LOSO  — leave-one-SITE-out (train one site, test the other; the hard
            cross-site extrapolation regime where a physics prior *should*
            matter most). Target scaler refit on the training site only.

We also compare fixed vs. homoscedastic-uncertainty multi-task weighting.
PINN pathway only (no GNN) so the physics effect is isolated; the two sites
are ~70 km apart, so the spatial graph cannot bridge them anyway.

Resume-aware: writes results/physics_study.json after every setting.
Run:  python run_physics_study.py        (M=5, 600 epochs; ~45-60 min)
      python run_physics_study.py --quick
"""

from __future__ import annotations

import argparse, json, os
import numpy as np

from pinngnn.config import CFG, TARGET_COLS
from pinngnn.data import load_dataset
from pinngnn.train import run_cv, loso_folds
from sklearn.model_selection import LeaveOneOut


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=".")
    ap.add_argument("--out", default="results")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ds = load_dataset(args.data)
    N = len(ds.df)
    loo = list(LeaveOneOut().split(np.arange(N)))
    loso, sites = loso_folds(ds)

    base = dict(CFG.__dict__)
    base.update(data_dir=args.data, out_dir=args.out, device_pref=args.device,
                hidden=192, dropout=0.2)
    if args.quick:
        base.update(epochs=200, patience=60, n_ensemble=2)
    else:
        base.update(epochs=600, patience=80, n_ensemble=5)

    lambdas = [0.0, 1e-2, 5e-2, 1e-1, 3e-1, 1.0]
    # (name, lambda, weighting, protocol)
    settings = []
    for lam in lambdas:
        for proto in ("LOO", "LOSO"):
            settings.append((f"fixed_lam{lam:g}_{proto}", lam, "fixed", proto))
    # uncertainty weighting at lambda=0 and lambda=0.1, both protocols
    for lam in (0.0, 1e-1):
        for proto in ("LOO", "LOSO"):
            settings.append((f"unc_lam{lam:g}_{proto}", lam, "uncertainty", proto))

    ckpt = os.path.join(args.out, "physics_study.json")
    done = json.load(open(ckpt)) if os.path.exists(ckpt) else {}
    if done:
        print(f"resuming; done: {list(done)}")

    for name, lam, weight, proto in settings:
        if name in done:
            print(f"[skip] {name}"); continue
        cfg = CFG.__class__(**{**base, "lambda_phys": lam, "mt_weighting": weight,
                               "physics_mode": "maxwell"})
        folds = loo if proto == "LOO" else loso
        refit = (proto == "LOSO")
        r = run_cv(ds, cfg, use_gnn=False, folds=folds, label=name,
                   refit_scaler=refit, verbose=False)
        row = {c: {"r2": float(r[c]["r2"]), "rmse": float(r[c]["rmse"])} for c in TARGET_COLS}
        row["meanR2"] = float(np.mean([r[c]["r2"] for c in TARGET_COLS]))
        # mean over the 4 non-anomaly targets (exclude iperm)
        row["meanR2_4"] = float(np.mean([r[c]["r2"] for c in TARGET_COLS if c != "iperm"]))
        done[name] = row
        json.dump(done, open(ckpt, "w"), indent=2)
        print(f"[done] {name:28s} meanR2={row['meanR2']:+.3f}  "
              f"meanR2(4)={row['meanR2_4']:+.3f}", flush=True)

    _report(done, lambdas)
    print(f"\nsaved {ckpt}")


def _report(done, lambdas):
    print("\n" + "=" * 70)
    print("PHYSICS-LOSS SWEEP  (PINN, fixed weights)  —  mean R2 over 5 targets")
    print("=" * 70)
    print(f"{'lambda_fu':>10}" + f"{'LOO':>12}{'LOSO':>12}")
    for lam in lambdas:
        loo = done.get(f"fixed_lam{lam:g}_LOO", {}).get("meanR2", float('nan'))
        lso = done.get(f"fixed_lam{lam:g}_LOSO", {}).get("meanR2", float('nan'))
        print(f"{lam:>10g}{loo:>12.3f}{lso:>12.3f}")
    # physics effect = best lambda>0 minus lambda=0
    for proto in ("LOO", "LOSO"):
        base = done.get(f"fixed_lam0_{proto}", {}).get("meanR2")
        best = max((done[f"fixed_lam{l:g}_{proto}"]["meanR2"]
                    for l in lambdas if l > 0 and f"fixed_lam{l:g}_{proto}" in done),
                   default=None)
        if base is not None and best is not None:
            print(f"  {proto}: physics effect (best lam>0 − lam0) = {best - base:+.3f}")
    print("\nUncertainty weighting (lam=0.1) vs fixed (lam=0.1):")
    for proto in ("LOO", "LOSO"):
        u = done.get(f"unc_lam0.1_{proto}", {}).get("meanR2")
        f = done.get(f"fixed_lam0.1_{proto}", {}).get("meanR2")
        if u is not None and f is not None:
            print(f"  {proto}: {u:+.3f} (unc) vs {f:+.3f} (fixed)  Δ={u-f:+.3f}")


if __name__ == "__main__":
    main()
