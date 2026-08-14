#!/usr/bin/env python
"""
run_semisup.py — does folding the dense (unlabeled) EM transect into the graph
help? Compares three models under identical LOO-CV and budget:

    PINN          local MLP only (no graph)
    PINN-GNN      MLP + GCN over the 59 labelled points only
    SemiSup-GNN   MLP + GCN over labelled + ~500 unlabeled transect nodes

All share physics_mode=maxwell, lambda_fu, ensemble M and epochs, so the only
difference is the spatial mechanism. Honest apples-to-apples.

Transductive setup: unlabeled + held-out node features participate in message
passing; only training-node *labels* enter the loss (standard, leakage-free).

Run:  python run_semisup.py            (M=3, 500 epochs; ~35-45 min)
      python run_semisup.py --quick
"""
from __future__ import annotations

import argparse, copy, json, os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut

from pinngnn.config import CFG, TARGET_COLS
from pinngnn.data import load_dataset, COIL_GEOM, HCP_IDX
from pinngnn.transect import load_unlabeled_nodes
from pinngnn.models import SemiSupPINNGNN, build_knn_adj
from pinngnn.physics import PhysicsLoss
from pinngnn.train import run_loo, PHYS_DEVICE

DEV = torch.device("cpu")


def _phys_loss(mode):
    geom = {s: [COIL_GEOM[s][i] for i in HCP_IDX] for s in COIL_GEOM}
    return PhysicsLoss(geom, site1_key="middelkerke", mode=mode).to(PHYS_DEVICE)


def run_semisup(ds, cfg, X_un, xy_un, label="SemiSup-GNN", verbose=False):
    """Transductive semi-supervised LOO-CV with unlabeled transect nodes."""
    n_lab = len(ds.df)
    em_lab = ds.df[ds.em_cols].values.astype(np.float32)          # (n_lab,12) std
    em_all = torch.tensor(np.vstack([em_lab, X_un]), device=DEV)  # (n_all,12)
    X_full = torch.tensor(ds.df[ds.feat_cols].values.astype(np.float32), device=DEV)
    xy_all = np.vstack([ds.xy, xy_un])
    adj = build_knn_adj(xy_all, cfg.gnn_k, cfg.gnn_max_dist).to_sparse().to(DEV)
    lab_idx = torch.arange(n_lab, device=DEV)

    y = torch.tensor(ds.df[TARGET_COLS].values.astype(np.float32), device=DEV)
    mean = torch.tensor(ds.scaler_tgt.mean_, dtype=torch.float32)
    std = torch.tensor(ds.scaler_tgt.scale_, dtype=torch.float32)
    eca = torch.tensor(ds.eca_obs); coil_s = torch.tensor(ds.coil_s)
    site1 = torch.tensor((ds.df["site"] == "middelkerke").values)
    w = torch.tensor(cfg.target_weights)
    phys = _phys_loss(cfg.physics_mode)
    use_phys = cfg.physics_mode != "off" and cfg.lambda_phys > 0

    n_un = len(X_un)
    print(f"\n[{label}] LOO-CV  n_lab={n_lab}  n_unlabeled={n_un}  "
          f"graph={len(xy_all)}  M={cfg.n_ensemble}  epochs={cfg.epochs}  "
          f"lam={cfg.lambda_phys}", flush=True)

    use_val = getattr(cfg, "select", "train") == "val"
    pred_mean = np.zeros((n_lab, 5))
    for fold, (tr, te) in enumerate(LeaveOneOut().split(np.arange(n_lab))):
        tr_t = torch.tensor(tr); ti = te[0]
        ens = []
        for seed in range(cfg.n_ensemble):
            if use_val:
                rng = np.random.default_rng(1000 + seed)
                n_val = max(6, int(round(getattr(cfg, "val_frac", 0.12) * len(tr))))
                vsel = np.zeros(len(tr), bool)
                vsel[rng.choice(len(tr), size=n_val, replace=False)] = True
                fit_t = torch.tensor(tr[~vsel]); val_t = torch.tensor(tr[vsel])
            else:
                fit_t, val_t = tr_t, None
            torch.manual_seed(seed)
            model = SemiSupPINNGNN(len(ds.feat_cols), gcn_in=12, hidden=cfg.hidden,
                                   dropout=cfg.dropout, gnn_hidden=cfg.gnn_hidden).to(DEV)
            opt = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
            sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs,
                                                       eta_min=cfg.lr * cfg.eta_min_ratio)
            best, best_state, pat = float("inf"), None, 0
            for _ in range(cfg.epochs):
                model.train()
                pred = model(X_full, em_all, adj, lab_idx)       # (n_lab,5)
                l_data = torch.mean(w * (pred[fit_t] - y[fit_t]) ** 2)
                if use_phys:
                    pr = pred[tr_t] * std + mean
                    l_phys = phys(pr, eca[tr_t], coil_s[tr_t], site1[tr_t])
                    loss = l_data + cfg.lambda_phys * l_phys
                else:
                    loss = l_data
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step(); sch.step()
                if use_val:
                    model.eval()
                    with torch.no_grad():
                        pv = model(X_full, em_all, adj, lab_idx)
                        cur = torch.mean(w * (pv[val_t] - y[val_t]) ** 2).item()
                else:
                    cur = loss.item()
                if cur < best - 1e-7:
                    best, best_state, pat = cur, copy.deepcopy(model.state_dict()), 0
                else:
                    pat += 1
                    if pat >= cfg.patience:
                        break
            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                p = model(X_full, em_all, adj, lab_idx)[ti:ti + 1]
            ens.append(ds.scaler_tgt.inverse_transform(p.cpu().numpy()))
        pred_mean[ti] = np.concatenate(ens, 0).mean(0)
        if verbose and (fold + 1) % 10 == 0:
            print(f"  fold {fold+1}/{n_lab}", flush=True)

    true = ds.scaler_tgt.inverse_transform(ds.df[TARGET_COLS].values)
    res = {}
    for i, c in enumerate(TARGET_COLS):
        res[c] = {"r2": r2_score(true[:, i], pred_mean[:, i]),
                  "rmse": float(np.sqrt(mean_squared_error(true[:, i], pred_mean[:, i])))}
    for c in TARGET_COLS:
        print(f"  {c:>6}: R2={res[c]['r2']:+.3f}  RMSE={res[c]['rmse']:.4f}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="."); ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-unlabeled", type=int, default=250, help="per site")
    ap.add_argument("--lam", type=float, default=0.01)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    base = dict(CFG.__dict__)
    base.update(device_pref="cpu", physics_mode="maxwell", lambda_phys=args.lam)
    base.update(epochs=(150 if args.quick else 500),
                patience=(40 if args.quick else 80),
                n_ensemble=(2 if args.quick else 3))
    cfg = CFG.__class__(**base)

    ds = load_dataset(args.data)
    X_un, xy_un, _ = load_unlabeled_nodes(args.data, ds.scaler_em, ds.em_cols,
                                          n_per_site=args.n_unlabeled)

    out = {}
    out["PINN"] = run_loo(ds, cfg, use_gnn=False, label="PINN", verbose=False)
    out["PINN-GNN"] = run_loo(ds, cfg, use_gnn=True, label="PINN-GNN", verbose=False)
    out["SemiSup-GNN"] = run_semisup(ds, cfg, X_un, xy_un, verbose=False)

    print("\n" + "=" * 64)
    print(f"SEMI-SUPERVISED COMPARISON  (LOO-CV, M={cfg.n_ensemble}, "
          f"epochs={cfg.epochs}, lam={cfg.lambda_phys})")
    print("=" * 64)
    print(f"{'model':<14}" + "".join(f"{c:>9}" for c in TARGET_COLS) + f"{'mean':>9}")
    for m, r in out.items():
        vals = [r[c]["r2"] for c in TARGET_COLS]
        print(f"{m:<14}" + "".join(f"{v:>9.3f}" for v in vals) + f"{np.mean(vals):>9.3f}")

    dump = {m: {c: {"r2": float(r[c]["r2"]), "rmse": float(r[c]["rmse"])}
                for c in TARGET_COLS} for m, r in out.items()}
    json.dump(dump, open(os.path.join(args.out, "semisup.json"), "w"), indent=2)
    print(f"\nsaved {args.out}/semisup.json")


if __name__ == "__main__":
    main()
