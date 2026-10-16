"""Fig. sites: the two Belgian fields, their surveys and their laboratory targets.

    PYTHONPATH=. .venv/bin/python CEA_v1/figures/make_fig_sites.py

(a, b) every DUALEM sounding coloured by the deepest HCP coil (LIN EC_a, mS/m),
with the 15 sampling locations; (c) the five targets of the 60 cores by field.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402
from style import plt  # noqa: E402

sys.path.insert(0, str(style.ROOT))
from pinngnn.config import TARGET_COLS  # noqa: E402
from pinngnn.data import load_dataset  # noqa: E402

SURVEY = {"middelkerke": ("middelkerke_421S_raw.csv", "HCP4QP", "DUALEM-421S, HCP 4 m"),
          "proefhoeve": ("proefhoeve_21HS_raw.csv", "HCP2QP", "DUALEM-21HS, HCP 2 m")}
SUB = {"middelkerke": "saline coastal polder", "proefhoeve": "freshwater inland farm"}


def main():
    style.apply()
    ds = load_dataset(str(style.DATA))
    Y = ds.scaler_tgt.inverse_transform(ds.df[TARGET_COLS].values)
    fig = plt.figure(figsize=(style.W_FULL, style.W_FULL * 0.62))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.6, 0.8], hspace=0.55, wspace=0.7,
                          left=0.06, right=0.985, top=0.9, bottom=0.08)
    for col, f in enumerate(SURVEY):
        csv, ch, inst = SURVEY[f]
        df = pd.read_csv(style.DATA / csv)
        locs = pd.read_csv(style.DATA / f"{f}_samp_locations.csv")
        x0, y0 = df["x"].min(), df["y"].min()
        ax = fig.add_subplot(gs[0, col * 2:col * 2 + 2])
        v = df[ch].values
        lo, hi = np.nanpercentile(v, [2, 98])
        sc = ax.scatter(df["x"] - x0, df["y"] - y0, c=v, cmap="cividis", s=1.4, vmin=lo, vmax=hi,
                        rasterized=True, linewidths=0)
        ax.scatter(locs["x"] - x0, locs["y"] - y0, s=30, facecolor=style.FIELD["middelkerke"],
                   edgecolor="white", linewidths=1.0, zorder=5)
        ax.set_aspect("equal")
        ax.set_title(f"{style.FIELD_NAME[f]}: {SUB[f]}", fontsize=8.5, pad=4)
        ax.set_xlabel("Easting (m)")
        if col == 0:
            ax.set_ylabel("Northing (m)")
        cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
        cb.set_label(f"EC$_a$, {inst} (mS m$^{{-1}}$)", fontsize=6.5)
        cb.ax.tick_params(labelsize=6)
        ax.legend(handles=[
            Line2D([0], [0], marker="o", ls="none", ms=3, mfc="#6f6b4f", mec="none",
                   label=f"{len(df):,} soundings"),
            Line2D([0], [0], marker="o", ls="none", ms=5.5, mfc=style.FIELD["middelkerke"], mec="white",
                   label=f"{len(locs)} locations × 2 depths")],
            loc="upper right", fontsize=6, frameon=True, facecolor="white", edgecolor=style.GRID,
            framealpha=1.0, handletextpad=0.3, borderpad=0.4)
        style.letter(ax, "ab"[col], dx=-0.08, dy=1.06)

    site = ds.df["site"].values
    for j, t in enumerate(TARGET_COLS):
        ax = fig.add_subplot(gs[1, j])
        for xi, f in enumerate(SURVEY):
            d = Y[site == f, j]
            parts = ax.violinplot([d], positions=[xi], widths=0.8, showextrema=False)
            for b in parts["bodies"]:
                b.set_facecolor(style.FIELD[f]); b.set_alpha(0.3); b.set_edgecolor(style.FIELD[f]); b.set_lw(0.7)
            jit = xi + (np.random.default_rng(j).random(len(d)) - 0.5) * 0.3
            ax.scatter(jit, d, s=3.5, color=style.FIELD[f], lw=0, zorder=3)
            ax.plot([xi - 0.22, xi + 0.22], [np.median(d)] * 2, color=style.FIELD[f], lw=1.3, zorder=4)
        ax.set_xticks([0, 1], ["Mk", "Ph"])
        ax.set_title(style.SHORT[t], fontsize=8, pad=2)
        ax.set_ylabel(style.UNIT[t], fontsize=6.5, labelpad=1)
        if j == 0:
            style.letter(ax, "c", dx=-0.45, dy=1.12)
    fig.text(0.5, 0.0, "Mk, Middelkerke; Ph, Proefhoeve. Points are cores, bars medians, shading kernel densities.",
             ha="center", fontsize=6.3, color=style.GREY_DARK)
    style.save(fig, "fig_sites", dpi=1000)


if __name__ == "__main__":
    main()
