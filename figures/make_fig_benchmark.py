"""Fig. benchmark: per-field accuracy of PINN-GNN and the strongest baselines on the
Mendoza et al. (2025) protocol (median test R2 over the same 100 splits).

    PYTHONPATH=. .venv/bin/python CEA_v1/figures/make_fig_benchmark.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402
from style import plt  # noqa: E402
from make_tables import FIELDS, PUBLISHED, mendoza_scores  # noqa: E402

SHOW = [("LS2 (Mendoza et al.)", "LS2, train-selected", style.MENDOZA, None),
        ("RF", "Random forest", style.GREY_LITE, None),
        ("GPR", "Gaussian process", style.GREY_MID, None),
        ("TabPFN", "TabPFN", style.TABPFN, None),
        ("PINN-GNN", "PINN-GNN (ours)", style.OURS, None)]


def main():
    style.apply()
    scores = {m: mendoza_scores(m) for m, *_ in SHOW}
    fig, axes = plt.subplots(1, 2, figsize=(style.W_FULL, style.W_FULL * 0.33), sharey=True)
    x = np.arange(6)
    w = 0.8 / (len(SHOW) + 1)
    for ax, f, l in zip(axes, FIELDS, "ab"):
        pub = np.r_[PUBLISHED[f], np.mean(PUBLISHED[f])]
        ax.bar(x - 0.4 + w / 2, pub, w, color="white", edgecolor=style.MENDOZA, hatch="////", lw=0.6,
               label="LS2, published$^\\dagger$")
        for i, (m, name, c, _) in enumerate(SHOW, 1):
            v = np.r_[scores[m][f], scores[m][f].mean()]
            ax.bar(x - 0.4 + w / 2 + i * w, np.clip(v, -0.3, None), w, color=c, lw=0, label=name)
            if m == "PINN-GNN":
                for xi, vi in zip(x, v):
                    ax.text(xi - 0.4 + w / 2 + i * w, max(vi, 0) + 0.015, f"{vi + 0.0:.2f}".replace("-0.00", "0.00"), ha="center",
                            va="bottom", fontsize=5.6, color=style.OURS, rotation=90)
        ax.axhline(0, color=style.INK, lw=0.5)
        ax.axvline(4.5, color=style.GRID, lw=0.8)
        ax.set_xticks(x, [style.SHORT[t] for t in style.TARGETS] + ["Mean"])
        ax.set_ylim(-0.3, 1.0)
        ax.set_title(f"{style.FIELD_NAME[f]}", fontweight="bold")
        style.letter(ax, l)
    axes[0].set_ylabel("Median test $R^2$ (100 splits)")
    axes[0].text(0.0, -0.27, "bars below $-0.3$ are clipped", transform=axes[0].get_xaxis_transform(),
                 fontsize=5.6, color=style.GREY_DARK)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.08), handlelength=1.2,
               columnspacing=1.0)
    fig.tight_layout(w_pad=1.0)
    style.save(fig, "fig_benchmark")


if __name__ == "__main__":
    main()
