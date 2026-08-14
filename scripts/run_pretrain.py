#!/usr/bin/env python
"""
run_pretrain.py — physics-based pretraining (lever 3).

Pretrain the PINN encoder+head on physics-synthesised EM->soil pairs (Fu 2021 +
differentiable Maxwell forward), then fine-tune on the 59 real samples under
LOO-CV. Compared head-to-head with from-scratch training at the same fine-tune
budget. Pretraining uses only synthetic data, so it is reused across all folds
with no label leakage.

Run:  python run_pretrain.py            (n_syn=8000, M=5; ~20 min)
      python run_pretrain.py --quick
"""
from __future__ import annotations

import argparse, copy, json, os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut

from pinngnn.config import CFG, TARGET_COLS
from pinngnn.data import load_dataset, COIL_GEOM, HCP_IDX
from pinngnn import synth
from pinngnn.models import PINN
from pinngnn.physics import PhysicsLoss
from pinngnn.train import run_loo, PHYS_DEVICE

DEV = torch.device("cpu")


def pretrain(X_syn, Y_syn, cfg, epochs, seed=0):
    torch.manual_seed(seed)
    model = PINN(X_syn.shape[1], cfg.hidden, cfg.dropout).to(DEV)
    X = torch.tensor(X_syn); Y = torch.tensor(Y_syn)
    w = torch.tensor(cfg.target_weights)
    opt = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=cfg.lr * 0.01)
    n, bs = len(X), 512
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            pred = model(X[idx])
            loss = torch.mean(w * (pred - Y[idx]) ** 2)
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    return model.state_dict()


def loo_finetune(ds, cfg, init_state, ft_epochs, label="PINN+pretrain"):
    """
    LOO-CV with an identical fine-tune loop; `init_state` is the warm-start
    state dict, or None for a cold (random-init) start. Comparing the two with
    everything else fixed isolates the effect of physics pretraining.
    """
    geom = {s: [COIL_GEOM[s][i] for i in HCP_IDX] for s in COIL_GEOM}
    phys = PhysicsLoss(geom, "middelkerke", cfg.physics_mode).to(PHYS_DEVICE)
    X = torch.tensor(ds.df[ds.feat_cols].values.astype(np.float32))
    y = torch.tensor(ds.df[TARGET_COLS].values.astype(np.float32))
    mean = torch.tensor(ds.scaler_tgt.mean_, dtype=torch.float32)
    std = torch.tensor(ds.scaler_tgt.scale_, dtype=torch.float32)
    eca = torch.tensor(ds.eca_obs); coil_s = torch.tensor(ds.coil_s)
    site1 = torch.tensor((ds.df["site"] == "middelkerke").values)
    w = torch.tensor(cfg.target_weights)
    use_phys = cfg.physics_mode != "off" and cfg.lambda_phys > 0
    N = len(ds.df)
    pred_mean = np.zeros((N, 5))
    print(f"\n[{label}] LOO-CV  N={N}  ft_epochs={ft_epochs}  M={cfg.n_ensemble}", flush=True)
    for fold, (tr, te) in enumerate(LeaveOneOut().split(np.arange(N))):
        tr_t = torch.tensor(tr); ti = te[0]
        ens = []
        for seed in range(cfg.n_ensemble):
            torch.manual_seed(1000 + seed)
            model = PINN(len(ds.feat_cols), cfg.hidden, cfg.dropout).to(DEV)
            if init_state is not None:
                model.load_state_dict(copy.deepcopy(init_state))       # warm start
            opt = optim.AdamW(model.parameters(), lr=cfg.lr * 0.5,
                              weight_decay=cfg.weight_decay)
            sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ft_epochs, eta_min=1e-5)
            best, bs_state, pat = float("inf"), None, 0
            for _ in range(ft_epochs):
                model.train()
                pred = model(X[tr_t])
                l = torch.mean(w * (pred - y[tr_t]) ** 2)
                if use_phys:
                    pr = pred * std + mean
                    l = l + cfg.lambda_phys * phys(pr, eca[tr_t], coil_s[tr_t], site1[tr_t])
                opt.zero_grad(); l.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step(); sch.step()
                c = l.item()
                if c < best - 1e-7:
                    best, bs_state, pat = c, copy.deepcopy(model.state_dict()), 0
                else:
                    pat += 1
                    if pat >= cfg.patience:
                        break
            model.load_state_dict(bs_state); model.eval()
            with torch.no_grad():
                ens.append(ds.scaler_tgt.inverse_transform(model(X[ti:ti + 1]).numpy()))
        pred_mean[ti] = np.concatenate(ens, 0).mean(0)
    true = ds.scaler_tgt.inverse_transform(ds.df[TARGET_COLS].values)
    res = {c: {"r2": r2_score(true[:, i], pred_mean[:, i]),
               "rmse": float(np.sqrt(mean_squared_error(true[:, i], pred_mean[:, i])))}
           for i, c in enumerate(TARGET_COLS)}
    for c in TARGET_COLS:
        print(f"  {c:>6}: R2={res[c]['r2']:+.3f}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="."); ap.add_argument("--out", default="results")
    ap.add_argument("--n-syn", type=int, default=8000)
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    base = dict(CFG.__dict__)
    base.update(device_pref="cpu", physics_mode="maxwell", lambda_phys=args.lam)
    base.update(epochs=(500 if not args.quick else 200),
                patience=(80 if not args.quick else 40),
                n_ensemble=(5 if not args.quick else 2))
    cfg = CFG.__class__(**base)
    pre_epochs = 60 if args.quick else 200
    ft_epochs = 200 if args.quick else 400

    ds = load_dataset(args.data)
    X_syn, Y_syn, info = synth.generate(ds, n=args.n_syn, seed=0)
    frac, total = synth.validate_realism(ds, info)
    print(f"[synth] n={len(X_syn)}  realism (sign agreement)={frac:.2f} over {total} links")

    print("[pretrain] training encoder on synthetic physics data ...", flush=True)
    pretrained = pretrain(X_syn, Y_syn, cfg, pre_epochs)

    # identical fine-tune loop, cold (random) vs warm (physics-pretrained) init
    scratch = loo_finetune(ds, cfg, None, ft_epochs, label="PINN cold-start")
    pre = loo_finetune(ds, cfg, pretrained, ft_epochs, label="PINN + pretrain")

    print("\n" + "=" * 64)
    print(f"PHYSICS PRETRAINING  (LOO-CV, M={cfg.n_ensemble}, lam={cfg.lambda_phys}, "
          f"identical fine-tune loop)")
    print("=" * 64)
    print(f"{'model':<18}" + "".join(f"{c:>9}" for c in TARGET_COLS) + f"{'mean':>9}")
    for name, r in [("cold start", scratch), ("+ physics pretrain", pre)]:
        v = [r[c]["r2"] for c in TARGET_COLS]
        print(f"{name:<18}" + "".join(f"{x:>9.3f}" for x in v) + f"{np.mean(v):>9.3f}")
    d = [pre[c]["r2"] - scratch[c]["r2"] for c in TARGET_COLS]
    print(f"{'delta':<18}" + "".join(f"{x:>+9.3f}" for x in d) + f"{np.mean(d):>+9.3f}")

    dump = {"scratch": {c: scratch[c] for c in TARGET_COLS},
            "pretrain": {c: pre[c] for c in TARGET_COLS}}
    json.dump({k: {c: {"r2": float(v[c]["r2"]), "rmse": float(v[c]["rmse"])}
                   for c in TARGET_COLS} for k, v in dump.items()},
              open(os.path.join(args.out, "pretrain.json"), "w"), indent=2)
    print(f"\nsaved {args.out}/pretrain.json")


if __name__ == "__main__":
    main()
