"""Ordinary kriging with an automatically fitted variogram.

Follows automap::autofitVariogram (Hiemstra et al., 2009), which the LimeSoDa and
KpR benchmarks call from R: an experimental variogram on automap's default lag
bins, weighted least-squares fits (gstat fit.method 7, weights N_j / h_j^2) of
spherical, exponential, Gaussian and Matérn (Stein) models, and the fit with the
lowest weighted SSE wins.

Leave-one-out kriging uses Dubrule's (1983) closed form, exact for global
ordinary kriging, so KpR features cost one matrix inverse instead of n solves.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist
from scipy.special import gamma as gamma_fn, kv

# automap defaults
_BOUNDARIES = np.array([2, 4, 6, 9, 12, 15, 25, 35, 50, 65, 80, 100]) * 0.35 / 100
_KAPPAS = (0.05, *np.round(np.arange(0.2, 2.01, 0.1), 2), 5.0, 10.0)
_MIN_PAIRS = 5


def _correlation(model, h, rng, kappa=0.5):
    """Correlation rho(h) of a unit-sill model; the variogram is nugget + psill * (1 - rho)."""
    r = np.asarray(h, float) / rng
    if model == "Sph":
        return np.where(r < 1, 1 - 1.5 * r + 0.5 * r ** 3, 0.0)
    if model == "Exp":
        return np.exp(-r)
    if model == "Gau":
        return np.exp(-r ** 2)
    if model == "Ste":  # Matérn, Stein's parameterisation (gstat "Ste")
        x = 2 * np.sqrt(kappa) * r
        with np.errstate(invalid="ignore"):
            rho = 2 ** (1 - kappa) / gamma_fn(kappa) * x ** kappa * kv(kappa, x)
        return np.where(x > 0, np.nan_to_num(rho), 1.0)
    raise ValueError(model)


@dataclass(frozen=True)
class Variogram:
    model: str
    nugget: float
    psill: float
    range: float
    kappa: float = 0.5

    @property
    def sill(self):
        return self.nugget + self.psill

    def __call__(self, h):
        """Semivariance; zero at h = 0 (the nugget is a discontinuity)."""
        h = np.asarray(h, float)
        g = self.nugget + self.psill * (1 - _correlation(self.model, h, self.range, self.kappa))
        return np.where(h > 0, g, 0.0)

    def cov(self, h):
        return self.sill - self(h)


def experimental_variogram(xy, z):
    """automap's binned semivariogram: returns lag mean distance, semivariance and pair count."""
    d, g = pdist(xy), 0.5 * pdist(z[:, None], "sqeuclidean")
    diag = np.hypot(*np.ptp(xy, axis=0))
    edges = [0.0, *(_BOUNDARIES * diag)]
    # merge bins with too few pairs into their right neighbour, as automap does
    while True:
        counts = np.histogram(d, edges)[0]
        small = np.flatnonzero(counts < _MIN_PAIRS)
        if small.size == 0 or len(edges) <= 3:
            break
        i = small[0]
        del edges[i + 1 if i + 1 < len(edges) - 1 else i]
    idx = np.digitize(d, edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    n = np.bincount(idx[ok], minlength=len(edges) - 1)
    keep = n > 0
    dist = np.bincount(idx[ok], d[ok], len(edges) - 1)[keep] / n[keep]
    gam = np.bincount(idx[ok], g[ok], len(edges) - 1)[keep] / n[keep]
    return dist, gam, n[keep]


def fit_variogram(xy, z):
    """Best of Sph / Exp / Gau / Ste(kappa) by weighted SSE, automap-style initial values."""
    xy, z = np.asarray(xy, float), np.asarray(z, float)
    dist, gam, n = experimental_variogram(xy, z)
    w = n / dist ** 2
    diag = np.hypot(*np.ptp(xy, axis=0))
    x0 = np.array([gam.min(), max(np.mean([gam.max(), np.median(gam)]) - gam.min(), 1e-12), 0.1 * diag])
    scale = np.array([gam.max(), gam.max(), diag]) + 1e-12
    best, best_sse = None, np.inf
    candidates = [("Sph", 0.5), ("Exp", 0.5), ("Gau", 0.5)] + [("Ste", k) for k in _KAPPAS]
    for model, kappa in candidates:
        def resid(p):
            v = Variogram(model, *(p * scale), kappa=kappa)
            return np.sqrt(w) * (v(dist) - gam)
        sol = least_squares(resid, x0 / scale, bounds=([0, 0, 1e-6], [np.inf, np.inf, np.inf]))
        sse = float(np.sum(sol.fun ** 2))
        if sse < best_sse:
            best, best_sse = Variogram(model, *(sol.x * scale), kappa=kappa), sse
    return best


def krige(xy, z, xy_new, vgm=None, n_neighbours=None):
    """Ordinary kriging at xy_new. Returns (prediction, kriging variance).

    With n_neighbours, each target uses only its nearest training points (for dense surveys).
    """
    xy, z, xy_new = (np.asarray(a, float) for a in (xy, z, xy_new))
    vgm = vgm or fit_variogram(xy, z)
    if n_neighbours is None or n_neighbours >= len(xy):
        return _krige_global(xy, z, xy_new, vgm)
    _, nbr = cKDTree(xy).query(xy_new, k=n_neighbours)
    pred, var = np.empty(len(xy_new)), np.empty(len(xy_new))
    for i, j in enumerate(nbr):
        p, v = _krige_global(xy[j], z[j], xy_new[i:i + 1], vgm)
        pred[i], var[i] = p[0], v[0]
    return pred, var


def _system(xy, vgm):
    n = len(xy)
    k = np.ones((n + 1, n + 1))
    k[:n, :n] = vgm.cov(cdist(xy, xy))
    k[n, n] = 0.0
    return k


def _krige_global(xy, z, xy_new, vgm):
    n = len(xy)
    rhs = np.ones((n + 1, len(xy_new)))
    rhs[:n] = vgm.cov(cdist(xy, xy_new))
    sol = np.linalg.solve(_system(xy, vgm), rhs)
    lam, mu = sol[:n], sol[n]
    return lam.T @ z, vgm.sill - np.sum(lam * rhs[:n], 0) - mu


def krige_loo(xy, z, vgm=None):
    """Leave-one-out ordinary kriging at every training point (Dubrule, 1983).

    Returns (prediction, kriging variance) as if each point were predicted from the others.
    """
    xy, z = np.asarray(xy, float), np.asarray(z, float)
    vgm = vgm or fit_variogram(xy, z)
    q = np.linalg.inv(_system(xy, vgm))
    qd = np.diag(q)[: len(xy)]
    resid = (q[: len(xy), : len(xy)] @ z) / qd
    return z - resid, 1.0 / qd
