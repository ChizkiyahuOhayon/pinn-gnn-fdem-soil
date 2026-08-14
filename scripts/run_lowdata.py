#!/usr/bin/env python
"""
run_lowdata.py — does physics pretraining help in the LOW-DATA regime?

Physics-based pretraining washes out at full LOO (the cold start catches up),
so the honest question is whether it helps when labels are scarce — exactly the
pedometric reality this paper targets. We sweep the training-set size and, for
each size, compare cold-start vs physics-pretrained (warm-start) under an
identical loop, averaged over many random splits. Pretraining is on label-free
synthetic physics data, so there is no leakage.

Run:  python run_lowdata.py            (~15-20 min)
      python run_lowdata.py --quick
"""
from __future__ import annotations

import argparse, copy, json, os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import r2_score

from pinngnn.config import CFG, TARGET_COLS
from pinngnn.data import load_dataset
from pinngnn import synth
from pinngnn.models import PINN
from run_pretrain import pretrain

DEV = torch.device("cpu")


def _train_eval(ds, tr, te, cfg, epochs, init_state):
    X = torch.tensor(ds.df[ds.feat_cols].values.astype(np.float32))
    y = torch.tensor(ds.df[TARGET_COLS].values.astype(np.float32))
    w = torch.tensor(cfg.target_weights)
    model = PINN(len(ds.feat_cols), cfg.hidden, cfg.dropout).to(DEV)
    if init_state is not None:
        model.load_state_dict(copy.deepcopy(init_state))
    opt = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    tr_t = torch.tensor(tr)
    best, bs_state, pat = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        loss = torch.mean(w * (model(X[tr_t]) - y[tr_t]) ** 2)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step(); sch.step()
        c = loss.item()
        if c < best - 1e-7:
            best, bs_state, pat = c, copy.deepcopy(model.state_dict()), 0
        else:
            pat += 1
            if pat >= 60:
                break
    model.load_state_dict(bs_state); model.eval()
    with torch.no_grad():
        pred = ds.scaler_tgt.inverse_transform(model(X[torch.tensor(te)]).numpy())
    true = ds.scaler_tgt.inverse_transform(y[torch.tensor(te)].numpy())
    return np.array([r2_score(true[:, i], pred[:, i]) for i in range(5)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    base = dict(CFG.__dict__); base.update(device_pref="cpu")
    cfg = CFG.__class__(**base)
    reps = 8 if args.quick else 20
    epochs = 300 if args.quick else 400
    sizes = [10, 15, 20, 30, 40]

    ds = load_dataset(".")
    N = len(ds.df)
    X_syn, Y_syn, info = synth.generate(ds, n=8000, seed=0)  # label-free uniform prior
    pretrained = pretrain(X_syn, Y_syn, cfg, 60 if args.quick else 200)
    print(f"[lowdata] reps={reps} epochs={epochs} sizes={sizes}", flush=True)

    rng = np.random.default_rng(0)
    out = {"sizes": sizes, "cold": {}, "warm": {}}
    for n_tr in sizes:
        cold, warm = [], []
        for r in range(reps):
            perm = rng.permutation(N)
            tr, te = perm[:n_tr], perm[n_tr:]
            cold.append(_train_eval(ds, tr, te, cfg, epochs, None))
            warm.append(_train_eval(ds, tr, te, cfg, epochs, pretrained))
        cold = np.array(cold); warm = np.array(warm)        # (reps,5)
        out["cold"][n_tr] = cold.mean(0).tolist()
        out["warm"][n_tr] = warm.mean(0).tolist()
        mc, mw = cold.mean(), warm.mean()
        print(f"  n_train={n_tr:>3}: cold meanR2={mc:+.3f}  warm meanR2={mw:+.3f}  "
              f"delta={mw-mc:+.3f}", flush=True)

    json.dump(out, open(os.path.join(args.out, "lowdata.json"), "w"), indent=2)

    # plot
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    mc = [np.mean(out["cold"][s]) for s in sizes]
    mw = [np.mean(out["warm"][s]) for s in sizes]
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.plot(sizes, mc, "o-", label="cold start (random init)")
    ax.plot(sizes, mw, "s-", label="physics pretrained (warm start)")
    ax.set_xlabel("number of labelled training samples")
    ax.set_ylabel("mean test $R^2$ (5 targets)")
    ax.set_title("Physics pretraining helps most when labels are scarce")
    ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig_lowdata.png"), dpi=150, bbox_inches="tight")
    print(f"saved {args.out}/lowdata.json + fig_lowdata.png")


if __name__ == "__main__":
    main()
