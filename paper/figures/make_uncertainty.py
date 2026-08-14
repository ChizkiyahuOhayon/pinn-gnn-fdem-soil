"""
Predictive uncertainty and extrapolation.

The wall-to-wall predictions carry a deep-ensemble spread (ten seeds). Here we
show (a,b) where the model is uncertain across each field --- the aggregate
relative ensemble standard deviation, averaged over the five targets and scaled
by each target's calibration spread --- and (c) that this uncertainty is not
arbitrary: it grows with the Mahalanobis distance of a sounding's EM response
from the 59-sample calibration set, i.e. the model reports low confidence
exactly where it extrapolates beyond the data it was calibrated on.

Sources: results_v5/fullfield_{site}.npz (real ensemble mean + std);
calibration statistics from the matched 59 soil-EM pairs.
"""
import numpy as np
import figstyle as style
from figstyle import plt
import sys, pathlib
sys.path.insert(0, str(style.ROOT))
sys.path.insert(0, str(pathlib.Path(style.ROOT) / "scripts"))
import run_v5_fullfield as ff
from pinngnn.config import CFG
from pinngnn.data import load_dataset
import os
os.chdir(style.ROOT)   # pinngnn loaders use repo-relative data paths

style.apply()
BLUE, VER, TEAL, GD, GM, INK = (style.BLUE, style.VERMILION, style.TEAL,
                                style.GREY_DARK, style.GREY_MID, style.INK)
SITES = ["middelkerke", "proefhoeve"]
SLAB = {"middelkerke": "Middelkerke", "proefhoeve": "Proefhoeve"}
PROPS = ["vwc", "CEC", "clay", "bd", "iperm"]

ds = load_dataset(CFG.data_dir)
phys_sc = ff.build_phys_scaler(ds)
scale = ds.scaler_tgt.scale_                       # per-target calibration spread
n_em = len(ds.em_cols)
cal_em = ds.df[ds.em_cols].values                 # (59, 12) standardised
mu = cal_em.mean(0)
cov_inv = np.linalg.pinv(np.cov(cal_em, rowvar=False) + 1e-6 * np.eye(n_em))

D = {}
for s in SITES:
    d = np.load(style.R_V5 / f"fullfield_{s}.npz")
    X, xy = ff.grid_features(s, ff.SITES[s][0], ff.SITES[s][1], ff.SITES[s][2],
                             ds, phys_sc)
    em = X[:, :n_em]
    diff = em - mu
    maha = np.sqrt(np.einsum("ij,jk,ik->i", diff, cov_inv, diff))
    rel = np.mean([d[f"std_{p}"] / scale[i] for i, p in enumerate(PROPS)], axis=0)
    D[s] = dict(x=xy[:, 0] - xy[:, 0].min(), y=xy[:, 1] - xy[:, 1].min(),
                rel=rel, maha=maha, clay_std=d["std_clay"])

fig = plt.figure(figsize=(style.W_FULL, style.W_FULL * 0.34))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.25], wspace=0.30,
                      left=0.045, right=0.965, top=0.88, bottom=0.17)

# shared uncertainty scale across sites
vmax = np.percentile(np.concatenate([D[s]["rel"] for s in SITES]), 98)

for c, s in enumerate(SITES):
    ax = fig.add_subplot(gs[0, c])
    sc = ax.scatter(D[s]["x"], D[s]["y"], c=D[s]["rel"], s=1.6, cmap="magma_r",
                    vmin=0, vmax=vmax, rasterized=True, linewidths=0)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_edgecolor(GM); sp.set_linewidth(0.5)
    ax.set_title(SLAB[s], fontsize=7.4)
    style.panel_letter(ax, "ab"[c], dx=-0.02, dy=1.02)
    cax = ax.inset_axes([0.0, -0.11, 1.0, 0.045])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=5.4, length=1.8, pad=1); cb.outline.set_linewidth(0.4)
    if c == 0:
        cax.set_xlabel("mean relative ensemble s.d. (over 5 targets)",
                       fontsize=5.8, labelpad=2)

# panel c: uncertainty vs distance-from-calibration
axc = fig.add_subplot(gs[0, 2])
for s, col, mk in [("middelkerke", VER, "o"), ("proefhoeve", BLUE, "o")]:
    m = D[s]["maha"]; u = D[s]["clay_std"]
    idx = np.random.default_rng(0).choice(len(m), size=min(4000, len(m)), replace=False)
    axc.scatter(m[idx], u[idx], s=1.0, color=col, alpha=0.25, rasterized=True,
                linewidths=0, label=SLAB[s])
    # binned median trend
    bins = np.linspace(np.percentile(m, 1), np.percentile(m, 99), 9)
    bc = 0.5 * (bins[1:] + bins[:-1])
    med = [np.median(u[(m >= bins[i]) & (m < bins[i+1])]) for i in range(len(bins)-1)]
    axc.plot(bc, med, color=col, lw=1.6, zorder=5)
axc.set_xlabel("Mahalanobis distance from calibration set")
axc.set_ylabel("clay predictive s.d. (%)")
axc.legend(loc="upper right", fontsize=6, markerscale=5, handletextpad=0.4)
axc.set_ylim(bottom=0)
axc.set_xlim(0, 40)
style.panel_letter(axc, "c", dx=-0.12, dy=1.02)
axc.text(0.98, 0.05, "uncertainty rises where the model extrapolates",
         transform=axc.transAxes, ha="right", fontsize=5.6, color=GD, style="italic")

fig.text(0.045, 0.975, "Predictive uncertainty tracks extrapolation from the calibration set",
         fontsize=8, fontweight="bold", va="top")

style.save(fig, "fig_uncertainty")
