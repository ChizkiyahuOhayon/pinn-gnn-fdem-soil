"""
viz.py — summary tables and figures (R2 bar chart, observed-vs-predicted scatter).
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import TARGET_COLS, TARGET_UNITS


def print_table(title, results_by_method, metric="r2"):
    print(f"\n=== {title} ===")
    print(f"{'method':<18}" + "".join(f"{c:>9}" for c in TARGET_COLS))
    print("-" * (18 + 9 * len(TARGET_COLS)))
    for name, res in results_by_method.items():
        print(f"{name:<18}" + "".join(f"{res[c][metric]:>9.3f}" for c in TARGET_COLS))


def plot_r2_bar(results_by_method, out_path):
    methods = list(results_by_method)
    x = np.arange(len(TARGET_COLS))
    w = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, m in enumerate(methods):
        vals = [results_by_method[m][c]["r2"] for c in TARGET_COLS]
        ax.bar(x + i * w, vals, w, label=m)
    ax.axhspan(-3, 0, color="0.9", zorder=0)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x + 0.4 - w / 2)
    ax.set_xticklabels(TARGET_COLS)
    ax.set_ylabel("LOO-CV $R^2$")
    ax.set_title("LOO-CV $R^2$ by method")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] saved {out_path}")


def plot_scatter(results, out_path, site_mask=None):
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.2))
    for ax, col in zip(axes, TARGET_COLS):
        r = results[col]
        yt, yp, ys = r["y_true"], r["y_pred"], r.get("y_std")
        if site_mask is not None:
            for m, c, lab in ((site_mask, "C1", "Middelkerke"),
                              (~site_mask, "C0", "Proefhoeve")):
                ax.errorbar(yt[m], yp[m], yerr=None if ys is None else ys[m],
                            fmt="o", ms=4, color=c, alpha=0.7, label=lab)
        else:
            ax.errorbar(yt, yp, yerr=ys, fmt="o", ms=4, alpha=0.7)
        lo, hi = min(yt.min(), yp.min()), max(yt.max(), yp.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set_title(f"{col}  $R^2$={r['r2']:.3f}")
        ax.set_xlabel(f"observed {TARGET_UNITS[col]}")
        ax.set_ylabel("predicted")
    if site_mask is not None:
        axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] saved {out_path}")
