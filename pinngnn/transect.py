"""
transect.py — load the dense (unlabeled) EM survey transect for semi-supervised
graph learning.

Each site has ~30 000 surface EM measurements (the same 12 channels as the
labelled cores, no soil labels). We spatially thin them to a few hundred nodes
per site and standardise the 12 EM channels with the *labelled* EM scaler so the
unlabeled nodes live in exactly the same feature space. These nodes enrich the
spatial graph around the sparse labelled points (the dense transect that the
paper itself flags as unused).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import (COIL_QP_421S, COIL_IP_421S, COIL_QP_21HS, COIL_IP_21HS,
                   GENERIC_QP, GENERIC_IP)

_SITES = {
    "middelkerke": ("middelkerke_421S_raw.csv", COIL_QP_421S + COIL_IP_421S),
    "proefhoeve": ("proefhoeve_21HS_raw.csv", COIL_QP_21HS + COIL_IP_21HS),
}


def _grid_thin(xy: np.ndarray, n_target: int, seed: int = 0) -> np.ndarray:
    """Return indices of a spatially even subsample (one point per grid cell)."""
    rng = np.random.default_rng(seed)
    x, y = xy[:, 0], xy[:, 1]
    # choose grid resolution so #cells ~ n_target
    span_x, span_y = np.ptp(x) + 1e-9, np.ptp(y) + 1e-9
    cells = max(int(np.sqrt(n_target * span_x / span_y)), 1)
    gx = np.clip(((x - x.min()) / span_x * cells).astype(int), 0, cells - 1)
    gy = np.clip(((y - y.min()) / span_y * cells).astype(int), 0, cells - 1)
    keep = {}
    for i, key in enumerate(zip(gx, gy)):
        keep.setdefault(key, []).append(i)
    return np.array([rng.choice(v) for v in keep.values()])


def load_unlabeled_nodes(data_dir: str, scaler_em, em_cols, n_per_site: int = 400,
                         seed: int = 0):
    """
    Returns (X_em_std, xy, site) for thinned unlabeled transect nodes pooled over
    both sites. X_em_std is standardised with the labelled EM scaler and column-
    aligned to em_cols (C1..C6 QP, C1..C6 IP).
    """
    feats, coords, sites = [], [], []
    for site, (csv, raw_cols) in _SITES.items():
        em = pd.read_csv(f"{data_dir}/{csv}")
        em = em.rename(columns=dict(zip(raw_cols, GENERIC_QP + GENERIC_IP)))
        em = em.dropna(subset=GENERIC_QP + GENERIC_IP)
        idx = _grid_thin(em[["x", "y"]].values, n_per_site, seed)
        sub = em.iloc[idx]
        feats.append(sub[em_cols].values.astype(np.float32))
        coords.append(sub[["x", "y"]].values.astype(np.float64))
        sites += [site] * len(sub)
    X = np.vstack(feats)
    X = scaler_em.transform(X).astype(np.float32)   # align to labelled space
    xy = np.vstack(coords)
    return X, xy, np.array(sites)
