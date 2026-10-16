"""Fig. scatter: observed against predicted values under leave-one-out, PINN-GNN against the
strongest baseline of the same protocol, one panel per property.

    PYTHONPATH=. .venv/bin/python CEA_v1/figures/make_fig_scatter.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402
from style import plt  # noqa: E402
from make_tables import BASELINES, SITE, Y, exists, pooled_scores  # noqa: E402


def oof(method):
    preds, tests = style.load_split_preds("loo", method)
    P = np.full_like(Y, np.nan)
    for p, te in zip(preds, tests):
        P[te] = p
    return P


def main():
    style.apply()
    cands = [m for m in BASELINES if exists("loo", m)]
    best = max(cands, key=lambda m: pooled_scores("loo", m).mean())
    ours, base = oof("PINN-GNN"), oof(best)
    fig, axes = plt.subplots(1, 5, figsize=(style.W_FULL, style.W_FULL * 0.25))
    for k, (ax, t) in enumerate(zip(axes, style.TARGETS)):
        y = Y[:, k]
        lo, hi = y.min() - 0.05 * np.ptp(y), y.max() + 0.05 * np.ptp(y)
        ax.plot([lo, hi], [lo, hi], color=style.GREY_MID, lw=0.6, ls="--", zorder=1)
        ax.scatter(y, base[:, k], s=9, marker="s", facecolor="none", edgecolor=style.GREY_MID, lw=0.6,
                   zorder=2, label=best)
        for f, mk in (("middelkerke", "D"), ("proefhoeve", "o")):
            m = SITE == f
            ax.scatter(y[m], ours[m, k], s=10, marker=mk, color=style.OURS, alpha=0.9, lw=0, zorder=3,
                       label=f"PINN-GNN, {style.FIELD_NAME[f]}")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_title(style.SHORT[t])
        ax.set_xlabel(f"Observed ({style.UNIT[t]})", fontsize=7)
        r_o, r_b = r2_score(y, ours[:, k]), r2_score(y, base[:, k])
        ax.text(0.04, 0.96, f"$R^2$ {r_o:.2f}\n", transform=ax.transAxes, va="top", fontsize=6.8, color=style.OURS)
        ax.text(0.04, 0.96, f"\n$R^2$ {r_b:.2f}", transform=ax.transAxes, va="top", fontsize=6.8, color=style.GREY_DARK)
    axes[0].set_ylabel("Predicted")
    h, lab = axes[0].get_legend_handles_labels()
    lab = [x if x != best else {"GPR": "Gaussian process", "TabPFN": "TabPFN"}.get(best, best) for x in lab]
    fig.legend(h, lab, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.1), handletextpad=0.3)
    fig.tight_layout(w_pad=0.6)
    style.save(fig, "fig_scatter")
    print("strongest LOO baseline:", best)


if __name__ == "__main__":
    main()
