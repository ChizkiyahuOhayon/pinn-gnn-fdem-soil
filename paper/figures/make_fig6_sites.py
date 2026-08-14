"""
fig6_sites.py — Study sites and calibration heterogeneity (real data).

a  Middelkerke (saline coastal polder): DUALEM-421S survey, deepest-coil
   apparent response, with the 30 cLHS soil cores overlaid.
b  Proefhoeve (freshwater inland farm): DUALEM-21HS survey, same rendering.
c  The two sites span an order of magnitude in apparent response and
   contrasting property regimes: distributions of the five laboratory
   targets by site (real soil-analysis values), the heterogeneity that a
   calibration model must decode from tens of samples.

All values are read from the raw UGent survey CSVs and soil-analysis tables.
"""
import numpy as np
import pandas as pd

import figstyle as style
from figstyle import plt

style.apply()
D = style.DATA

# ── load real surveys + samples ────────────────────────────────────────────
mk = pd.read_csv(D / "middelkerke_421S_raw.csv")
ph = pd.read_csv(D / "proefhoeve_21HS_raw.csv")
mk_s = pd.read_csv(D / "middelkerke_soil_analysis.csv")
ph_s = pd.read_csv(D / "proefhoeve_soil_analysis.csv")

# deepest HCP quadrature channel = deepest apparent response proxy
mk_deep = "HCP4QP"   # 4 m coil separation
ph_deep = "HCP2QP"   # 2 m coil separation (21HS)

TARGETS = ["vwc", "CEC", "clay", "bd", "iperm"]
TLAB = {"vwc": r"$\theta$", "CEC": "CEC", "clay": "Clay",
        "bd": r"$\rho_b$", "iperm": r"$\varepsilon''$"}
TUNIT = {"vwc": "m$^3$m$^{-3}$", "CEC": "cmol$_c$kg$^{-1}$", "clay": "%",
         "bd": "g cm$^{-3}$", "iperm": "–"}


def local_xy(df):
    return df["x"] - df["x"].min(), df["y"] - df["y"].min()


fig = plt.figure(figsize=(style.W_FULL, style.W_FULL * 0.52))
gs = fig.add_gridspec(2, 5, height_ratios=[1.15, 1.0],
                      hspace=0.55, wspace=0.65,
                      left=0.06, right=0.98, top=0.9, bottom=0.12)

# ── a, b: survey maps ───────────────────────────────────────────────────────
for col, (df, dfs, ch, name, sub) in enumerate([
        (mk, mk_s, mk_deep, "Middelkerke", "saline coastal polder · DUALEM-421S"),
        (ph, ph_s, ph_deep, "Proefhoeve", "freshwater inland · DUALEM-21HS")]):
    ax = fig.add_subplot(gs[0, col * 2:col * 2 + 2])
    x, y = local_xy(df)
    v = df[ch].values
    vlo, vhi = np.nanpercentile(v, [2, 98])
    sc = ax.scatter(x, y, c=v, cmap="viridis", s=1.4, vmin=vlo, vmax=vhi,
                    rasterized=True, linewidths=0)
    sx, sy = dfs["x"] - df["x"].min(), dfs["y"] - df["y"].min()
    ax.scatter(sx, sy, s=16, facecolor="none", edgecolor="white",
               linewidths=1.3, zorder=5)
    ax.scatter(sx, sy, s=16, facecolor="none", edgecolor=style.INK,
               linewidths=0.6, zorder=6)
    ax.set_aspect("equal")
    ax.set_title(f"{name}\n{sub}", fontsize=7, pad=3)
    ax.set_xlabel("easting (m)")
    if col == 0:
        ax.set_ylabel("northing (m)")
    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label(f"{ch} (ppm)", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    style.panel_letter(ax, "ab"[col], dx=-0.14, dy=1.14)
    ax.text(0.98, 0.02, f"{len(df):,} soundings\n{len(dfs)} cores",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5.5,
            color="white",
            bbox=dict(boxstyle="round,pad=0.2", fc=style.INK, ec="none",
                      alpha=0.55))

# ── c: target distributions by site ────────────────────────────────────────
for j, t in enumerate(TARGETS):
    ax = fig.add_subplot(gs[1, j])
    d1 = mk_s[t].dropna().values
    d2 = ph_s[t].dropna().values
    parts = ax.violinplot([d1, d2], positions=[0, 1], widths=0.8,
                          showextrema=False)
    for b, c in zip(parts["bodies"], [style.VERMILION, style.BLUE]):
        b.set_facecolor(c)
        b.set_alpha(0.35)
        b.set_edgecolor(c)
        b.set_linewidth(0.8)
    for xi, d, c in [(0, d1, style.VERMILION), (1, d2, style.BLUE)]:
        jit = xi + (np.random.RandomState(0).rand(len(d)) - 0.5) * 0.28
        ax.scatter(jit, d, s=3.5, color=c, alpha=0.8, linewidths=0, zorder=3)
        ax.plot([xi - 0.22, xi + 0.22], [np.median(d)] * 2, color=c, lw=1.4,
                zorder=4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Mk", "Ph"], fontsize=6)
    ax.set_title(f"{TLAB[t]}", fontsize=7.5, pad=2)
    ax.set_ylabel(TUNIT[t], fontsize=5.8, labelpad=1)
    ax.tick_params(axis="y", labelsize=5.5)
    if j == 0:
        style.panel_letter(ax, "c", dx=-0.42, dy=1.14)

fig.text(0.5, 0.005,
         "Mk = Middelkerke (saline)   Ph = Proefhoeve (freshwater)   "
         "violin = kernel density, points = individual cores, bar = median",
         ha="center", fontsize=5.6, color=style.GREY_DARK)

style.save(fig, "fig6_sites")
