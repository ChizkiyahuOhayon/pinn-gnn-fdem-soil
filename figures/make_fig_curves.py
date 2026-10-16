"""Curve figures: physics weight, data efficiency and cross-field transfer.

    PYTHONPATH=. .venv/bin/python CEA_v1/figures/make_fig_curves.py

fig_lambda    median per-field R2 against the physics weight (Mendoza protocol)
fig_learning  median per-field R2 against calibration cores per field and depth
fig_transfer  R2 on the target field after adding 2k target cores to the source field
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402
from style import plt  # noqa: E402
from make_tables import FIELDS, PUBLISHED, exists, mendoza_scores  # noqa: E402

COLOR = {"PINN-GNN": style.OURS, "w/o physics loss": style.OURS_LIGHT, "LS2 (Mendoza et al.)": style.MENDOZA,
         "GPR": style.GREY_MID, "RF": style.GREY_LITE, "TabPFN": style.TABPFN}
NAME = {"PINN-GNN": "PINN-GNN (ours)", "w/o physics loss": "PINN-GNN w/o physics", "GPR": "Gaussian process",
        "RF": "Random forest", "TabPFN": "TabPFN", "LS2 (Mendoza et al.)": "LS2, Mendoza et al."}


def fig_lambda():
    lams = [(0.0, "w/o physics loss", ""), (0.05, "PINN-GNN", "_lam0.05"), (0.1, "PINN-GNN", "_lam0.1"),
            (0.2, "PINN-GNN", ""), (0.4, "PINN-GNN", "_lam0.4")]
    lams = [l for l in lams if exists("mendoza", l[1] + l[2])]
    pts = {f: [] for f in FIELDS}
    theta = {f: [] for f in FIELDS}
    for lam, m, tag in lams:
        s = mendoza_scores(m + tag)
        for f in FIELDS:
            pts[f].append((lam, s[f].mean())); theta[f].append((lam, s[f][0]))
    fig, axes = plt.subplots(1, 2, figsize=(style.W_COL * 1.6, style.W_COL * 0.62))
    for ax, data, ylab, l in ((axes[0], pts, "mean median $R^2$", "a"), (axes[1], theta, r"median $R^2$, $\theta$", "b")):
        for f in FIELDS:
            x, y = np.array(data[f]).T
            ax.plot(x, y, "-o", color=style.FIELD[f], ms=3.5, lw=1.1, label=style.FIELD_NAME[f])
        ax.axvline(0.2, color=style.GRID, lw=3, zorder=0)
        ax.set_xlabel(r"physics weight $\lambda$"); ax.set_ylabel(ylab)
        style.letter(ax, l)
    for f in FIELDS:
        axes[0].axhline(np.mean(PUBLISHED[f]), color=style.FIELD[f], lw=0.7, ls=":")
    axes[0].legend(loc="best", fontsize=6.5)
    fig.tight_layout()
    style.save(fig, "fig_lambda")


def fig_learning():
    df = pd.read_csv(style.EXP / "learning_curve.csv")
    fig, axes = plt.subplots(1, 2, figsize=(style.W_COL * 1.6, style.W_COL * 0.62), sharey=False)
    for ax, f, l in zip(axes, FIELDS, "ab"):
        for m in df.method.unique():
            d = df[(df.method == m) & (df.field == f)].sort_values("n")
            ax.plot(d.n * 2, d["mean"], "-o", ms=3.2, lw=1.4 if m == "PINN-GNN" else 0.9,
                    color=COLOR.get(m, style.GREY_DARK), label=NAME.get(m, m), zorder=3 if m == "PINN-GNN" else 2)
        ax.axhline(np.mean(PUBLISHED[f]), color=style.MENDOZA, lw=0.7, ls=":")
        ax.set_title(style.FIELD_NAME[f]); ax.set_xlabel("calibration cores per field")
        style.letter(ax, l)
    axes[0].set_ylabel("mean median $R^2$")
    axes[1].legend(loc="lower right", fontsize=6)
    fig.tight_layout()
    style.save(fig, "fig_learning")


def fig_transfer():
    df = pd.read_csv(style.EXP / "transfer.csv")
    ks = sorted(df.k.unique())
    methods = [m for m in COLOR if m in set(df.method)]
    fig, axes = plt.subplots(1, 2, figsize=(style.W_COL * 1.6, style.W_COL * 0.62), sharey=True)
    w = 0.8 / len(methods)
    for ax, src, l in zip(axes, FIELDS, "ab"):
        tgt = [f for f in FIELDS if f != src][0]
        for i, m in enumerate(methods):
            v = [df[(df.method == m) & (df.source == src) & (df.k == k)]["mean"].values[0] for k in ks]
            ax.bar(np.arange(len(ks)) - 0.4 + w / 2 + i * w, np.clip(v, -0.5, None), w, color=COLOR[m], label=NAME[m])
        ax.axhline(0, color=style.INK, lw=0.5)
        ax.set_xticks(range(len(ks)), [f"{2 * k}" for k in ks])
        ax.set_xlabel("target-field cores added")
        ax.set_title(f"{style.FIELD_NAME[src]} $\\rightarrow$ {style.FIELD_NAME[tgt]}", fontsize=8)
        style.letter(ax, l)
    axes[0].set_ylabel("median $R^2$ on target field")
    axes[1].legend(loc="upper left", fontsize=6)
    fig.tight_layout()
    style.save(fig, "fig_transfer")


if __name__ == "__main__":
    style.apply()
    for fn, need in ((fig_lambda, None), (fig_learning, "learning_curve.csv"), (fig_transfer, "transfer.csv")):
        if need is None or (style.EXP / need).exists():
            fn()
