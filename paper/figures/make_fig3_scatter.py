"""
Figure 3 — observed vs predicted (PINN-GNN, full-fidelity LOO-CV).

Contract
  Core conclusion: PINN-GNN predictions are unbiased for theta, CEC, clay
  and rho_b, with ensemble spread tracking per-target difficulty.
  Evidence chain: one observed-vs-predicted panel per target with the 1:1
  line and M=10 ensemble-spread error bars; colour = site.
  Archetype: quantitative grid.

Requires results/preds_full.npz produced by dump_preds.py (a bit-identical
re-run of the overnight full-fidelity run_main.py sequence).
"""
import sys

import numpy as np
from sklearn.metrics import r2_score

import figstyle as style
from figstyle import plt

style.apply()

npz_path = style.R_MAIN / "preds_full.npz"
if not npz_path.exists():
    sys.exit("preds_full.npz not found - run dump_preds.py first")
d = np.load(npz_path, allow_pickle=True)
site1 = d["site1_mask"]
HAS_STD = "pinngnn_vwc_std" in d.files

fig, axes = plt.subplots(1, 5, figsize=(style.W_FULL, 1.72))
fig.subplots_adjust(wspace=0.42, left=0.055, right=0.995, top=0.84, bottom=0.21)

for k, (col, ax) in enumerate(zip(style.TARGETS, axes)):
    yt = d[f"pinngnn_{col}_true"]
    yp = d[f"pinngnn_{col}_pred"]
    ys = d[f"pinngnn_{col}_std"] if HAS_STD else None
    lo = min(yt.min(), yp.min())
    hi = max(yt.max(), yp.max())
    pad = 0.06 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    ax.plot([lo, hi], [lo, hi], ls=(0, (3, 2)), color=style.GREY_MID,
            lw=0.7, zorder=1)
    for mask, color, marker in ((site1, style.VERMILION, "D"),
                                (~site1, style.BLUE, "o")):
        ax.errorbar(yt[mask], yp[mask],
                    yerr=(ys[mask] if ys is not None else None), fmt=marker,
                    ms=2.8, mfc=color, mec="white", mew=0.3,
                    ecolor=style.GREY_LITE, elinewidth=0.7, capsize=0, zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_title(style.TARGET_LABELS[col], pad=3, fontsize=6.8)
    ax.text(0.05, 0.90, f"$R^2$ = {r2_score(yt, yp):.3f}",
            transform=ax.transAxes, fontsize=6)
    ax.set_xlabel("observed")
    if k == 0:
        ax.set_ylabel("predicted (LOO)")
    ax.locator_params(nbins=4)

# site legend once, in the last panel
axes[-1].plot([], [], "D", ms=2.8, mfc=style.VERMILION, mec="white", mew=0.3,
              ls="none", label="Middelkerke")
axes[-1].plot([], [], "o", ms=2.8, mfc=style.BLUE, mec="white", mew=0.3,
              ls="none", label="Proefhoeve")
axes[-1].legend(loc="lower right", fontsize=5.6, handletextpad=0.2,
                borderaxespad=0.2)

style.save(fig, "fig3_scatter")
