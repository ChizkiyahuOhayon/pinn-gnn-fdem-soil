"""
baselines.py — LOO-CV baselines on the 12 standardised raw EM channels
(paper Sec. 4.1): polynomial Ridge (degree 1-3), depth-stratified Poly-LS2,
RandomForest, GradientBoosting.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from .config import TARGET_COLS
from .data import Dataset


def _loo_predict(model, X, y):
    yp = np.zeros_like(y)
    for tr, te in LeaveOneOut().split(X):
        model.fit(X[tr], y[tr])
        yp[te] = model.predict(X[te])
    return yp


def _metrics(y_true, y_pred):
    out = {}
    for j, col in enumerate(TARGET_COLS):
        yt, yp = y_true[:, j], y_pred[:, j]
        out[col] = {"r2": r2_score(yt, yp),
                    "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
                    "y_true": yt, "y_pred": yp}
    return out


def run_baselines(ds: Dataset):
    X = ds.df[ds.em_cols].values
    Y = ds.scaler_tgt.inverse_transform(ds.df[TARGET_COLS].values)
    depths = ds.df["depth"].fillna(10).values
    top, sub = depths <= 15, depths > 15
    results = {}

    # polynomial Ridge, fixed degree
    for deg in (1, 2, 3):
        preds = np.zeros_like(Y)
        for j in range(5):
            pipe = Pipeline([("poly", PolynomialFeatures(deg, include_bias=False)),
                             ("reg", Ridge(alpha=1.0))])
            preds[:, j] = _loo_predict(pipe, X, Y[:, j])
        results[f"Poly-d{deg}-LT"] = _metrics(Y, preds)

    # depth-stratified, per-target best degree (Poly-LS2)
    preds = np.zeros_like(Y)
    for j in range(5):
        best_r2, best = -np.inf, np.zeros(len(Y))
        for deg in (1, 2, 3):
            pipe = Pipeline([("poly", PolynomialFeatures(deg, include_bias=False)),
                             ("reg", Ridge(alpha=1.0))])
            p = np.zeros(len(Y))
            if top.sum() > deg + 1:
                p[top] = _loo_predict(pipe, X[top], Y[top, j])
            if sub.sum() > deg + 1:
                p[sub] = _loo_predict(pipe, X[sub], Y[sub, j])
            r2 = r2_score(Y[:, j], p)
            if r2 > best_r2:
                best_r2, best = r2, p
        preds[:, j] = best
    results["Poly-LS2"] = _metrics(Y, preds)

    # tree ensembles
    for name, mk in (
        ("RandomForest", lambda: RandomForestRegressor(
            n_estimators=200, max_features="sqrt", random_state=42, n_jobs=-1)),
        ("GradientBoosting", lambda: GradientBoostingRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42)),
    ):
        preds = np.zeros_like(Y)
        for j in range(5):
            preds[:, j] = _loo_predict(mk(), X, Y[:, j])
        results[name] = _metrics(Y, preds)

    return results
