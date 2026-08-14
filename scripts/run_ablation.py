#!/usr/bin/env python
"""
run_ablation.py — eight-variant ablation study (paper Table 3).

  A0  PINN Full (no GCN)
  A1  No physics loss            (lambda_phys = 0)
  A2  No temperature correction  (drop *_tc features)
  A3  No depth ratio             (drop ratio_QP/ratio_IP)
  A4  Raw EM only                (12 channels + context)
  A5  Site 1 only (Middelkerke)  [independent target scaling]
  A6  Site 2 only (Proefhoeve)   [independent target scaling]
  A7  PINN-GNN (proposed)

Resume-aware: writes results/ablation.json after each variant.

Usage:
    source .venv/bin/activate
    python run_ablation.py            # M=3, 800 epochs (paper ablation setting)
    python run_ablation.py --quick
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.preprocessing import StandardScaler

from pinngnn.config import CFG, TARGET_COLS
from pinngnn.data import load_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("PINNGNN_DATA", "."))
    ap.add_argument("--out", default="results")
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--ensemble", type=int, default=None)
    args = ap.parse_args()

    base = CFG.quick() if args.quick else CFG
    # paper ablation budget: M=3, 800 epochs (relative comparison, not peak)
    overrides = {"data_dir": args.data, "out_dir": args.out, "device_pref": args.device}
    if not args.quick:
        overrides.update(epochs=800, patience=80, n_ensemble=3)
    if args.epochs is not None:   overrides["epochs"] = args.epochs
    if args.ensemble is not None: overrides["n_ensemble"] = args.ensemble
    cfg = base.__class__(**{**base.__dict__, **overrides})
    os.makedirs(cfg.out_dir, exist_ok=True)

    from pinngnn.train import run_loo  # imported after cfg for clarity

    ds = load_dataset(cfg.data_dir)
    em, phys, aux = ds.em_cols, ds.phys_cols, ds.aux_cols
    ratio = ["ratio_QP", "ratio_IP"]
    tc = [c for c in phys if c.endswith("_tc")]
    full = ds.feat_cols

    # variant spec: (id, feat_cols, physics_mode, site, use_gnn)
    variants = [
        ("A0_PINN_full",   full,              "maxwell", None, False),
        ("A1_no_physloss", full,              "off",     None, False),
        ("A2_no_tempcorr", em + ratio + aux,  "maxwell", None, False),
        ("A3_no_ratio",    em + tc + aux,     "maxwell", None, False),
        ("A4_raw_em",      em + aux,          "maxwell", None, False),
        ("A5_site1",       full,              "maxwell", "middelkerke", False),
        ("A6_site2",       full,              "maxwell", "proefhoeve", False),
        ("A7_PINN_GNN",    full,              "maxwell", None, True),
    ]

    ckpt = os.path.join(cfg.out_dir, "ablation.json")
    done = json.load(open(ckpt)) if os.path.exists(ckpt) else {}
    if done:
        print(f"resuming; already done: {list(done)}")

    for name, feats, pmode, site, use_gnn in variants:
        if name in done:
            print(f"[skip] {name}")
            continue
        vcfg = cfg.__class__(**{**cfg.__dict__, "physics_mode": pmode})
        if site is None:
            dsub = ds
        else:
            dsub = ds.copy_subset((ds.df["site"] == site).values)
        res = run_loo(dsub, vcfg, use_gnn=use_gnn, feat_cols=feats, label=name)
        done[name] = {c: {"r2": float(res[c]["r2"]), "rmse": float(res[c]["rmse"])}
                      for c in TARGET_COLS}
        json.dump(done, open(ckpt, "w"), indent=2)
        print(f"  -> checkpoint saved ({name})")

    print(f"\n=== ABLATION R2 (LOO-CV) ===")
    print(f"{'variant':<16}" + "".join(f"{c:>9}" for c in TARGET_COLS))
    for name, *_ in variants:
        if name in done:
            row = done[name]
            print(f"{name:<16}" + "".join(f"{row[c]['r2']:>9.3f}" for c in TARGET_COLS))
    print(f"\nsaved {ckpt}")


if __name__ == "__main__":
    main()
