"""
synth.py — physics-based synthetic data generation for pretraining (lever 3).

We sample soil-property vectors from a distribution matched to the 59 real
samples (preserving their joint correlation structure), push them through the
Fu-2021 pedophysical model and the differentiable Maxwell forward to synthesise
full 12-channel EM responses, and build the same 24-d feature vector the real
pipeline uses. Pretraining an encoder on this teaches the physics-consistent
EM -> soil inverse mapping; fine-tuning then adapts it to the small real set.

Robustness choices that matter:
  * QP sign is flipped to the instrument convention (the forward's quadrature
    sign is opposite to the measured channels, as established empirically).
  * Synthetic features are standardised by *synthetic* statistics and real
    features by real statistics, so both live in ~N(0,1) and only the
    correlation *structure* needs to transfer (calibration cancels out).
  * validate_realism() checks that feature->target correlation signs agree
    between synthetic and real before we trust the synthetic set.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from .config import TARGET_COLS
from .data import COIL_GEOM, GENERIC_QP, GENERIC_IP
from . import physics as P

# physical clip ranges for sampled soil properties [vwc,CEC,clay,bd,iperm]
_LO = np.array([0.05, 1.0, 2.0, 0.85, 1.0])
_HI = np.array([0.60, 40.0, 70.0, 1.95, 60.0])
_SITES = ["middelkerke", "proefhoeve"]


def _forwards():
    return {s: P.MaxwellForward(COIL_GEOM[s]) for s in COIL_GEOM}  # all 6 coils


def generate(ds, n: int = 8000, seed: int = 0, sampling: str = "uniform"):
    """
    Returns (X_std, Y_std, info):
      X_std : (n,24) synthetic features, em/phys standardised by synthetic stats,
              aux raw — column order matches ds.feat_cols.
      Y_std : (n,5)  synthetic targets standardised with the REAL target scaler.

    sampling:
      'uniform'  — independent uniform draws over fixed PHYSICAL ranges. Uses NO
                   real labels, so pretraining on it is fully LOO-leakage-free
                   (the default; the defensible choice for the paper).
      'mvnormal' — multivariate normal fit to the real targets' joint
                   distribution. More realistic correlations but couples the
                   synthetic prior to the (pooled) real labels.
    """
    rng = np.random.default_rng(seed)

    if sampling == "mvnormal":
        Yz = ds.df[TARGET_COLS].values
        mu, cov = Yz.mean(0), np.cov(Yz.T)
        Yphys = np.clip(ds.scaler_tgt.inverse_transform(
            rng.multivariate_normal(mu, cov, size=n)), _LO, _HI)
    else:  # 'uniform' — physical prior, label-free
        Yphys = rng.uniform(_LO, _HI, size=(n, len(_LO)))
    theta, CEC, clay, rho_b, iperm = Yphys.T
    ecw = np.clip(iperm, 1, 100) * 0.01
    sigma = P.fu2021_sigma(torch.tensor(theta), torch.tensor(clay),
                           torch.tensor(rho_b), torch.tensor(ecw)).clamp(1e-3, 10).numpy()

    # synthesise 12-channel EM per site geometry
    site = rng.integers(0, 2, n)
    fwds = _forwards()
    EM = np.zeros((n, 12), np.float64)            # [C1..C6 QP, C1..C6 IP]
    temp = rng.normal(float(ds.df["temp"].mean()), float(ds.df["temp"].std()) + 1e-6, n)
    for si, sname in enumerate(_SITES):
        m = site == si
        if not m.any():
            continue
        qp, ip = fwds[sname].forward_qp_ip(torch.tensor(sigma[m]))
        EM[m, :6] = -qp.numpy()                   # flip QP to instrument sign
        EM[m, 6:] = ip.numpy()

    # engineered features (same definitions as data.py)
    eps = 1e-6
    ratio_qp = EM[:, 4] / (np.abs(EM[:, 0]) + eps)   # C5_QP / |C1_QP|
    ratio_ip = EM[:, 10] / (np.abs(EM[:, 6]) + eps)  # C5_IP / |C1_IP|
    tc = 1.0 / (1.0 + 0.02 * (temp - 25.0))
    qp_tc = EM[:, :6] * tc[:, None]                  # C1..C6 QP temp-corrected
    depth = rng.choice([10.0, 50.0], n)
    depth_bin = (depth > 15).astype(np.float64)
    depth_cont = depth / 50.0
    site_flag = (site == 0).astype(np.float64)       # middelkerke=1
    temp_norm = (temp - 25.0) / 5.0

    phys = np.column_stack([ratio_qp, ratio_ip, qp_tc])           # (n,8)
    aux = np.column_stack([depth_bin, depth_cont, site_flag, temp_norm])

    # standardise em & phys by synthetic stats; aux raw; targets by REAL scaler
    em_std = StandardScaler().fit_transform(EM)
    phys_std = StandardScaler().fit_transform(phys)
    X = np.column_stack([em_std, phys_std, aux]).astype(np.float32)
    Y = ((Yphys - ds.scaler_tgt.mean_) / ds.scaler_tgt.scale_).astype(np.float32)
    return X, Y, {"EM_raw": EM, "Yphys": Yphys}


def validate_realism(ds, info):
    """
    Compare the sign of feature->target correlations between synthetic and real.
    Returns the fraction of (em-channel, target) pairs whose correlation sign
    agrees — should be high (>~0.7) for pretraining to transfer.
    """
    EM = info["EM_raw"]; Y = info["Yphys"]
    real_em = ds.df[ds.em_cols].values
    real_y = ds.scaler_tgt.inverse_transform(ds.df[TARGET_COLS].values)
    agree, total = 0, 0
    for j in range(12):
        for k in range(5):
            rs = np.corrcoef(EM[:, j], Y[:, k])[0, 1]
            rr = np.corrcoef(real_em[:, j], real_y[:, k])[0, 1]
            if abs(rr) > 0.1:                      # only count real, non-trivial links
                total += 1
                agree += int(np.sign(rs) == np.sign(rr))
    return agree / max(total, 1), total
