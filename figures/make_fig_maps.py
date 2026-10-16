"""Map figures from scripts/run_fullfield.py and scripts/run_fullfield_baselines.py.

    PYTHONPATH=. .venv/bin/python CEA_v1/figures/make_fig_maps.py

fig_maps         topsoil (10 cm) maps of the five properties, both fields
fig_maps_sub     the same at 50 cm (appendix)
fig_uncertainty  ensemble spread relative to the field's range, three properties
fig_physics      measured against forward-modelled EC_a of a shallow and a deep coil
fig_compare      clay at 10 cm from PINN-GNN and three baselines, both fields
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402
from style import plt  # noqa: E402

FIELDS = ("middelkerke", "proefhoeve")
CMAP = {"vwc": "YlGnBu", "CEC": "cividis", "clay": "copper_r", "bd": "magma_r", "ecw": "viridis"}
COILS = {"middelkerke": ["HCP 1 m", "PRP 1.1 m", "HCP 2 m", "PRP 2.1 m", "HCP 4 m", "PRP 4.1 m"],
         "proefhoeve": ["HCP 0.5 m", "PRP 0.6 m", "HCP 1 m", "PRP 1.1 m", "HCP 2 m", "PRP 2.1 m"]}


def load(f):
    return dict(np.load(style.EXP / f"fullfield_{f}.npz"))


def cores(f):
    locs = pd.read_csv(style.DATA / f"{f}_samp_locations.csv")
    return locs["x"].values, locs["y"].values


def mapax(ax, d, v, cmap, vmin, vmax, f, ring=True):
    x0, y0 = d["x"].min(), d["y"].min()
    sc = ax.scatter(d["x"] - x0, d["y"] - y0, c=v, s=0.6, cmap=cmap, vmin=vmin, vmax=vmax, lw=0, rasterized=True)
    if ring:
        cx, cy = cores(f)
        ax.scatter(cx - x0, cy - y0, s=9, facecolor="none", edgecolor="white", lw=0.7, zorder=4)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    return sc


def maps(layer, stem):
    """Five properties x two fields; each panel has its own colour scale so that the
    within-field structure a map is used for stays visible."""
    D = {f: load(f) for f in FIELDS}
    fig, axes = plt.subplots(2, 5, figsize=(style.W_FULL, style.W_FULL * 0.62),
                             gridspec_kw={"height_ratios": [1.2, 1.0], "hspace": 0.35})
    for j, t in enumerate(style.TARGETS):
        for i, f in enumerate(FIELDS):
            v = D[f][f"{layer}_{t}"]
            vmin, vmax = np.percentile(v, [2, 98])
            sc = mapax(axes[i, j], D[f], v, CMAP[t], vmin, vmax, f)
            cb = fig.colorbar(sc, ax=axes[i, j], orientation="horizontal", fraction=0.05, pad=0.02, aspect=18)
            cb.ax.tick_params(labelsize=5.8)
            cb.locator = __import__("matplotlib").ticker.MaxNLocator(3); cb.update_ticks()
            if j == 0:
                axes[i, j].text(-0.1, 0.5, style.FIELD_NAME[f], transform=axes[i, j].transAxes,
                                rotation=90, va="center", ha="right", fontsize=8)
        axes[0, j].set_title(style.LABEL[t], fontsize=7.5)
    style.save(fig, stem, dpi=1000)


def uncertainty():
    D = {f: load(f) for f in FIELDS}
    show = ["vwc", "clay", "ecw"]
    fig, axes = plt.subplots(2, 3, figsize=(style.W_FULL * 0.72, style.W_FULL * 0.5),
                             gridspec_kw={"height_ratios": [1.2, 1.0]})
    for j, t in enumerate(show):
        rel = {f: D[f][f"top_{t}_std"] / np.ptp(D[f][f"top_{t}"]) for f in FIELDS}
        vmax = np.percentile(np.concatenate(list(rel.values())), 98)
        for i, f in enumerate(FIELDS):
            sc = mapax(axes[i, j], D[f], rel[f], "Reds", 0, vmax, f)
        cb = fig.colorbar(sc, ax=axes[:, j], orientation="horizontal", fraction=0.04, pad=0.03, aspect=22)
        cb.set_label(f"spread / range, {style.SHORT[t]}", fontsize=7); cb.ax.tick_params(labelsize=6)
        axes[0, j].set_title(style.SHORT[t], fontsize=8.5)
    for i, f in enumerate(FIELDS):
        axes[i, 0].text(-0.08, 0.5, style.FIELD_NAME[f], transform=axes[i, 0].transAxes, rotation=90,
                        va="center", ha="right", fontsize=8)
    style.save(fig, "fig_uncertainty", dpi=1000)


def physics():
    """Measured against forward-modelled readings. Both are shown as standardised log EC_a,
    the quantity the correlation in the right column scores; per-coil gains set the level."""
    D = {f: load(f) for f in FIELDS}
    fig = plt.figure(figsize=(style.W_FULL, style.W_FULL * 0.5))
    gs = fig.add_gridspec(2, 6, width_ratios=[1, 1, 1, 1, 0.15, 1.25], wspace=0.08, hspace=0.45,
                          left=0.04, right=0.99, top=0.92, bottom=0.16)
    def z(v):                                    # a few soundings read <= 0 (spikes): masked
        lv = np.log(np.where(v > 0, v, np.nan))
        return (lv - np.nanmean(lv)) / np.nanstd(lv)
    for i, f in enumerate(FIELDS):
        d = D[f]
        for j, c in enumerate((1, 4)):                           # a shallow PRP and a deep HCP coil
            for q, (kind, v) in enumerate((("measured", d["eca_obs"][:, c]), ("modelled", d["eca_pred"][:, c]))):
                ax = fig.add_subplot(gs[i, 2 * j + q])
                sc = mapax(ax, d, z(v), "cividis", -2, 2, f, ring=False)
                ax.set_title(f"{kind}, {COILS[f][c]}", fontsize=7)
                if j == q == 0:
                    ax.text(-0.06, 0.5, style.FIELD_NAME[f], transform=ax.transAxes, rotation=90,
                            va="center", ha="right", fontsize=8)
        ax = fig.add_subplot(gs[i, 5])
        ok = (d["eca_obs"] > 0).all(1)
        r = [np.corrcoef(np.log(d["eca_obs"][ok, c]), np.log(d["eca_pred"][ok, c]))[0, 1] for c in range(6)]
        ax.bar(range(6), r, color=[style.OURS if "PRP" in n else style.OURS_LIGHT for n in COILS[f]], width=0.7)
        ax.axhline(0, color=style.INK, lw=0.5)
        ax.set_xticks(range(6), [n.replace(" ", "\n", 1) for n in COILS[f]], fontsize=5.3)
        ax.set_ylim(-0.4, 1); ax.set_ylabel("correlation", fontsize=7)
        ax.set_title("measured vs modelled, per coil", fontsize=7)
    cax = fig.add_axes([0.2, 0.07, 0.3, 0.022])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_label("standardised log EC$_a$", fontsize=7); cb.ax.tick_params(labelsize=6)
    style.save(fig, "fig_physics", dpi=1000)


def compare():
    show = [("PINN-GNN", "PINN-GNN (ours)"), ("LS2 (Mendoza et al.)", "LS2, Mendoza et al."),
            ("RF", "Random forest"), ("TabPFN", "TabPFN")]
    t, k = "clay", 2
    fig, axes = plt.subplots(2, 4, figsize=(style.W_FULL * 0.8, style.W_FULL * 0.5),
                             gridspec_kw={"height_ratios": [1.2, 1.0]})
    for i, f in enumerate(FIELDS):
        d, b = load(f), dict(np.load(style.EXP / f"fullfield_baselines_{f}.npz"))
        vals = {"PINN-GNN": d["top_clay"], **{m: b[m][:, k] for m, _ in show[1:]}}
        vmin, vmax = np.percentile(vals["PINN-GNN"], [2, 98])
        for j, (m, name) in enumerate(show):
            sc = mapax(axes[i, j], d, vals[m], CMAP[t], vmin, vmax, f)
            if i == 0:
                axes[i, j].set_title(name, fontsize=8, color=style.OURS if m == "PINN-GNN" else style.INK,
                                     fontweight="bold" if m == "PINN-GNN" else "normal")
        cb = fig.colorbar(sc, ax=axes[i, :], fraction=0.025, pad=0.01)
        cb.set_label(style.LABEL[t], fontsize=7); cb.ax.tick_params(labelsize=6)
        axes[i, 0].text(-0.08, 0.5, style.FIELD_NAME[f], transform=axes[i, 0].transAxes, rotation=90,
                        va="center", ha="right", fontsize=8)
    style.save(fig, "fig_compare", dpi=1000)


if __name__ == "__main__":
    style.apply()
    maps("top", "fig_maps")
    maps("sub", "fig_maps_sub")
    uncertainty()
    physics()
    if all((style.EXP / f"fullfield_baselines_{f}.npz").exists() for f in FIELDS):
        compare()
