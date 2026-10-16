"""
benchmark.py — evaluation protocols and baselines on the two UGent fields.

Protocols
---------
mendoza_splits : the protocol of Mendoza et al. (2025, HESS 29:2837). Within each
                 field and depth layer, sklearn's train_test_split(test_size=0.3,
                 random_state=i) for i = 0..99; scores are the median over the
                 100 splits of the per-field test R2.
loo_splits     : leave-one-core-out over both fields pooled.
block_splits   : leave-one-spatial-block-out, k-means blocks on core locations.

Baselines
---------
Every baseline sees the same 24 inputs as PINN-GNN (12 EM channels, 8 engineered
EM features, depth, field and temperature) and the same training cores, and is
fitted per target. Preprocessing lives inside each pipeline, so it is fitted on
the training cores only. `mendoza_ls2` is the layer-specific polynomial model of
Mendoza et al. on a single quadrature channel; channel and per-layer degree are
chosen by leave-one-out on the training cores of each split.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import LeaveOneOut, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

from .geostat import fit_variogram, krige, krige_loo

SITES = ("middelkerke", "proefhoeve")


# ── protocols ──────────────────────────────────────────────────────────────
def mendoza_splits(site: np.ndarray, depth: np.ndarray, n: int = 100):
    """Mendoza et al. (2025): 70/30 split of every field x depth layer, i = 0..n-1."""
    splits = []
    for i in range(n):
        te = []
        for s in SITES:
            for d in (10, 50):
                idx = np.where((site == s) & (depth == d))[0]
                te += list(train_test_split(idx, test_size=0.3, random_state=i)[1])
        te = np.sort(te)
        splits.append((np.setdiff1d(np.arange(len(site)), te), te))
    return splits


def loo_splits(n: int):
    return list(LeaveOneOut().split(np.arange(n)))


def block_splits(xy: np.ndarray, site: np.ndarray, n_blocks: int = 8, seed: int = 0):
    """Leave one spatial block out; blocks are k-means clusters of core locations within each field."""
    block = np.zeros(len(xy), int)
    per_site = {s: n_blocks // len(SITES) for s in SITES}
    offset = 0
    for s in SITES:
        m = site == s
        km = KMeans(per_site[s], n_init=10, random_state=seed).fit(xy[m])
        block[m] = km.labels_ + offset
        offset += per_site[s]
    return [(np.where(block != b)[0], np.where(block == b)[0]) for b in range(offset)]


# ── baselines: fn(X, y, xy, strata, tr, te, seed) -> predictions at te ──────
def _sk(make):
    def fn(X, y, xy, strata, tr, te, seed):
        return np.ravel(make(seed).fit(X[tr], y[tr]).predict(X[te]))
    return fn


def _tabpfn(seed):
    from tabpfn import TabPFNRegressor
    return TabPFNRegressor(device="cpu", random_state=seed)


def tabpfn(X, y, xy, strata, tr, te, seed):
    return _tabpfn(seed).fit(X[tr], y[tr]).predict(X[te])


def kriging_prior(y, xy, strata, tr, te):
    """KpR features (Schmidinger et al., 2025): LOO kriging mean/variance at training cores,
    kriging mean/variance at test cores, one variogram per field x depth stratum."""
    f_tr, f_te = np.zeros((len(tr), 2)), np.zeros((len(te), 2))
    for g in np.unique(strata[tr]):
        a, b = strata[tr] == g, strata[te] == g
        vgm = fit_variogram(xy[tr][a], y[tr][a])
        f_tr[a] = np.column_stack(krige_loo(xy[tr][a], y[tr][a], vgm))
        if b.any():
            f_te[b] = np.column_stack(krige(xy[tr][a], y[tr][a], xy[te][b], vgm))
    return f_tr, f_te


def tabpfn_kpr(X, y, xy, strata, tr, te, seed):
    f_tr, f_te = kriging_prior(y, xy, strata, tr, te)
    return _tabpfn(seed).fit(np.hstack([X[tr], f_tr]), y[tr]).predict(np.hstack([X[te], f_te]))


def rf_kriging(X, y, xy, strata, tr, te, seed):
    """Random-forest regression kriging: RF trend + per-stratum ordinary kriging of OOB residuals."""
    rf = RandomForestRegressor(500, oob_score=True, random_state=seed, n_jobs=4).fit(X[tr], y[tr])
    res = y[tr] - rf.oob_prediction_
    out = rf.predict(X[te])
    for g in np.unique(strata[te]):
        a, b = strata[tr] == g, strata[te] == g
        out[b] += krige(xy[tr][a], res[a], xy[te][b], fit_variogram(xy[tr][a], res[a]))[0]
    return out


def mendoza_ls2(qp: np.ndarray):
    """Layer-specific polynomial on one quadrature channel (Mendoza et al., 2025), selection on training cores."""
    def poly(xa, ya, xb, deg):
        f = PolynomialFeatures(deg).fit(xa[:, None])
        return LinearRegression().fit(f.transform(xa[:, None]), ya).predict(f.transform(xb[:, None]))

    def fn(X, y, xy, strata, tr, te, seed):
        out = np.zeros(len(te))
        for g in np.unique(strata[te]):
            a, b = tr[strata[tr] == g], strata[te] == g
            best, best_err = (0, 0), np.inf
            for ch in range(qp.shape[1]):
                for deg in range(4):
                    if len(a) - 1 <= deg + 1:
                        continue
                    loo = [poly(qp[np.delete(a, j), ch], y[np.delete(a, j)], qp[a[[j]], ch], deg)[0]
                           for j in range(len(a))]
                    err = np.mean((np.array(loo) - y[a]) ** 2)
                    if err < best_err:
                        best, best_err = (ch, deg), err
            out[b] = poly(qp[a, best[0]], y[a], qp[te[b], best[0]], best[1])
        return out
    return fn


def baselines(qp: np.ndarray) -> dict:
    """Name -> baseline function. `qp` holds the raw quadrature channels for Mendoza's LS2."""
    return {
        "LS2 (Mendoza et al.)": mendoza_ls2(qp),
        "Ridge": _sk(lambda s: make_pipeline(StandardScaler(), RidgeCV(np.logspace(-3, 3, 13)))),
        "PLSR": _sk(lambda s: make_pipeline(StandardScaler(), PLSRegression(3))),
        "SVR": _sk(lambda s: make_pipeline(StandardScaler(), SVR(C=3.0, epsilon=0.05))),
        "GPR": _sk(lambda s: make_pipeline(StandardScaler(), GaussianProcessRegressor(
            ConstantKernel() * RBF(np.ones(1)) + WhiteKernel(0.1), normalize_y=True, random_state=s))),
        "MLP": _sk(lambda s: make_pipeline(StandardScaler(), MLPRegressor(
            (64, 32), alpha=1.0, max_iter=4000, random_state=s))),
        "RF": _sk(lambda s: RandomForestRegressor(500, random_state=s, n_jobs=4)),
        "CatBoost": _sk(lambda s: __import__("catboost").CatBoostRegressor(
            iterations=500, depth=4, learning_rate=0.05, random_seed=s, verbose=False,
            thread_count=4, allow_writing_files=False)),
        "RF-RK": rf_kriging,
        "TabPFN": tabpfn,
        "TabPFN-KpR": tabpfn_kpr,
    }


def per_field_r2(y_true: np.ndarray, y_pred: np.ndarray, site: np.ndarray):
    """{site: (5,) R2} on one test set."""
    from sklearn.metrics import r2_score
    return {s: np.array([r2_score(y_true[site == s, k], y_pred[site == s, k]) for k in range(y_true.shape[1])])
            for s in SITES}


# ── our model and its ablations: name -> (use_gnn, config overrides, input columns) ──
OURS = {
    "PINN-GNN": (True, {}, None),
    "w/o physics loss": (True, {"lambda_phys": 0.0}, None),
    "homogeneous earth": (True, {"physics_mode": "homogeneous"}, None),
    "w/o calibration": (True, {"learn_calibration": False}, None),
    "w/o GCN": (False, {}, None),
    "pooled normalisation": (True, {"target_norm": "pooled"}, None),
    "raw EM inputs": (True, {}, "raw"),
}


class Runner:
    """Runs any baseline or PINN-GNN variant by name on a (train, test) split of one dataset."""

    def __init__(self, ds, cfg):
        from .config import TARGET_COLS
        from .train import strata_of
        self.ds, self.cfg = ds, cfg
        self.Y = ds.scaler_tgt.inverse_transform(ds.df[TARGET_COLS].values)
        self.X = ds.df[ds.feat_cols].values
        self.xy, self.strata, self.site = ds.xy, strata_of(ds), ds.df["site"].values
        self.zoo = baselines(ds.scaler_em.inverse_transform(ds.df[ds.em_cols].values)[:, :6])

    def names(self):
        return list(self.zoo) + list(OURS)

    def __call__(self, name, tr, te, **overrides):
        """(len(te), 5) predictions in physical units. `overrides` adjust the PINN-GNN config."""
        from dataclasses import replace
        from .train import run_cv
        if name in OURS:
            gnn, over, cols = OURS[name]
            cfg = replace(self.cfg, **{**over, **overrides})
            cols = self.ds.em_cols + self.ds.aux_cols if cols == "raw" else None
            return run_cv(self.ds, cfg, gnn, [(tr, te)], feat_cols=cols, verbose=False)["pred"][te]
        return np.column_stack([self.zoo[name](self.X, self.Y[:, k], self.xy, self.strata, tr, te, seed=0)
                                for k in range(self.Y.shape[1])])
