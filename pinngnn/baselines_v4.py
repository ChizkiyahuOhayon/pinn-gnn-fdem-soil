"""
baselines_v4.py — expanded, dataset-agnostic baseline zoo for the v4 suite.

Twelve classical/ML regressors evaluated per target under arbitrary CV splits
(LOO, leave-one-block-out, leave-one-site-out). Every model runs inside a
Pipeline with median imputation + standardisation fitted on the training fold
only, so folds stay leakage-free. Complements the legacy Belgium-specific
polynomial baselines in baselines.py (Poly-LS2 needs the depth stratification
kept there).
"""

from __future__ import annotations

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR


def model_zoo(n_features: int, seed: int = 0) -> dict:
    """Name -> constructor (fresh estimator per fold)."""
    def wrap(reg):
        return lambda: Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("reg", reg()),
        ])

    # Small-N safe: PLS components capped low (block-level EMI features can be
    # rank-deficient), MLP kept small and strongly regularised.
    n_pls = max(1, min(4, n_features - 1))
    return {
        "Mean": wrap(lambda: DummyRegressor(strategy="mean")),
        "Ridge": wrap(lambda: Ridge(alpha=1.0)),
        "ElasticNet": wrap(lambda: ElasticNet(alpha=0.01, l1_ratio=0.5,
                                              max_iter=20000)),
        "PLSR": wrap(lambda: PLSRegression(n_components=n_pls)),
        "Poly2-Ridge": lambda: Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("poly", PolynomialFeatures(2, include_bias=False)),
            ("reg", Ridge(alpha=1.0)),
        ]),
        "kNN": wrap(lambda: KNeighborsRegressor(n_neighbors=5,
                                                weights="distance")),
        "SVR": wrap(lambda: SVR(kernel="rbf", C=10.0, gamma="scale",
                                epsilon=0.01)),
        "GPR": wrap(lambda: GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * RBF(length_scale=np.ones(1))
                   + WhiteKernel(noise_level=0.1),
            normalize_y=True, random_state=seed, n_restarts_optimizer=2)),
        "RandomForest": wrap(lambda: RandomForestRegressor(
            n_estimators=400, max_features="sqrt", min_samples_leaf=2,
            random_state=seed, n_jobs=-1)),
        "GradientBoosting": wrap(lambda: GradientBoostingRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.9, random_state=seed)),
        "MLP": wrap(lambda: MLPRegressor(hidden_layer_sizes=(32,),
                                         alpha=1.0, max_iter=4000,
                                         early_stopping=False,
                                         random_state=seed)),
    }


def _flat(pred) -> np.ndarray:
    pred = np.asarray(pred, dtype=float)
    return pred.ravel() if pred.ndim > 1 else pred


def evaluate_models(X: np.ndarray, Y: np.ndarray, target_names: list[str],
                    splits: list[tuple[np.ndarray, np.ndarray]],
                    seed: int = 0, models: dict | None = None,
                    verbose: bool = True):
    """
    Run every model in the zoo on every target under the given CV splits.

    X: (N, F) features; Y: (N, T) targets in physical units (NaN allowed —
    rows with NaN in a target are excluded for that target only).
    splits: list of (train_idx, test_idx) over rows of X.
    Returns {model: {target: {r2, rmse, mae, n, y_true, y_pred}}}.
    """
    models = models or model_zoo(X.shape[1], seed)
    results: dict = {}
    for name, make in models.items():
        results[name] = {}
        for j, tgt in enumerate(target_names):
            y = Y[:, j]
            pred = np.full(len(y), np.nan)
            for tr, te in splits:
                tr = tr[np.isfinite(y[tr])]
                te = te[np.isfinite(y[te])]
                if len(tr) < 3 or len(te) == 0:
                    continue
                est = make()
                est.fit(X[tr], y[tr])
                pred[te] = _flat(est.predict(X[te]))
            ok = np.isfinite(pred) & np.isfinite(y)
            if ok.sum() < 3:
                continue
            results[name][tgt] = {
                "r2": float(r2_score(y[ok], pred[ok])),
                "rmse": float(np.sqrt(mean_squared_error(y[ok], pred[ok]))),
                "mae": float(mean_absolute_error(y[ok], pred[ok])),
                "n": int(ok.sum()),
                "y_true": y[ok], "y_pred": pred[ok],
            }
        if verbose:
            mean_r2 = np.mean([v["r2"] for v in results[name].values()]) \
                if results[name] else float("nan")
            print(f"  [zoo] {name:<18} mean R2 {mean_r2:+.3f}", flush=True)
    return results


def strip_arrays(results: dict) -> dict:
    """JSON-serialisable copy (drop y_true/y_pred arrays)."""
    return {m: {t: {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}
                for t, d in targets.items()}
            for m, targets in results.items()}
