"""
Flagship data-squeeze figure: wall-to-wall predicted soil properties.

Mendoza et al. (2025) mapped only water content. We push the trained PINN-GNN
through every DUALEM sounding of both surveys and render all FIVE soil
properties as continuous topsoil maps (2 sites x 5 properties = 10 panels),
with the cLHS calibration cores overlaid. Colour scales are shared per property
across the two sites, so the coastal (Middelkerke) vs inland (Proefhoeve)
contrast in texture, CEC and permittivity is directly legible.

Source: experiments/results_v5/fullfield_{site}.npz (real ensemble predictions).
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import figstyle as style

style.apply()

SITES = ["middelkerke", "proefhoeve"]
SITE_LABEL = {"middelkerke": "Middelkerke", "proefhoeve": "Proefhoeve"}
SITE_SUB = {"middelkerke": "coastal · saline", "proefhoeve": "inland · freshwater"}
PROPS = ["vwc", "CEC", "clay", "bd", "iperm"]
CMAPS = {"vwc": "YlGnBu", "CEC": "YlOrBr", "clay": "viridis",
         "bd": "cividis", "iperm": "magma"}
TITLE = {"vwc": r"$\theta$  (m$^3$m$^{-3}$)", "CEC": r"CEC  (cmol$_c$kg$^{-1}$)",
         "clay": "Clay  (%)", "bd": r"$\rho_b$  (g cm$^{-3}$)",
         "iperm": r"$\varepsilon''$  (–)"}

data = {s: np.load(style.R_V5 / f"fullfield_{s}.npz") for s in SITES}
cores = {s: __import__("pandas").read_csv(style.DATA / f"{s}_samp_locations.csv")
         for s in SITES}

# shared per-property colour limits across both sites (2-98 pct)
lims = {}
for p in PROPS:
    allv = np.concatenate([data[s][f"mean_{p}"] for s in SITES])
    lims[p] = (np.percentile(allv, 2), np.percentile(allv, 98))

fig, axes = plt.subplots(2, 5, figsize=(style.W_FULL, style.W_FULL * 0.47))
plt.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.115,
                    wspace=0.09, hspace=0.13)

for r, s in enumerate(SITES):
    d = data[s]
    x, y = d["x"], d["y"]
    x = x - x.min(); y = y - y.min()
    for c, p in enumerate(PROPS):
        ax = axes[r, c]
        vmin, vmax = lims[p]
        sc = ax.scatter(x, y, c=d[f"mean_{p}"], s=1.4, cmap=CMAPS[p],
                        vmin=vmin, vmax=vmax, rasterized=True, linewidths=0)
        # cLHS cores
        cx = cores[s]["x"].values - d["x"].min()
        cy = cores[s]["y"].values - d["y"].min()
        ax.scatter(cx, cy, s=9, facecolor="none", edgecolor="white",
                   linewidths=0.7, zorder=5)
        ax.scatter(cx, cy, s=9, facecolor="none", edgecolor=style.INK,
                   linewidths=0.35, zorder=6)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(style.GREY_MID); sp.set_linewidth(0.5)
        if r == 0:
            ax.set_title(TITLE[p], fontsize=7.2, pad=3)
        # per-panel colourbar strip beneath the bottom row
        if r == 1:
            cax = ax.inset_axes([0.0, -0.13, 1.0, 0.045])
            cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
            cb.ax.tick_params(labelsize=5.2, length=1.8, pad=1)
            cb.outline.set_linewidth(0.4)
            cb.set_ticks([vmin, (vmin + vmax) / 2, vmax])
            cb.ax.set_xticklabels([f"{vmin:.2g}", "", f"{vmax:.2g}"])
    # scale bar on the first panel of each row (100 m)
    ax0 = axes[r, 0]
    ax0.plot([2, 2 + 100], [3, 3], color=style.INK, lw=1.4,
             solid_capstyle="butt")
    ax0.text(2, 7, "100 m", fontsize=5.3, color=style.INK)
    # rotated two-line site label to the left of each row
    ymid = 0.5
    axpos = ax0.get_position()
    yc = axpos.y0 + axpos.height / 2
    fig.text(0.018, yc, SITE_LABEL[s], rotation=90, va="center", ha="center",
             fontsize=8, fontweight="bold")
    fig.text(0.040, yc, SITE_SUB[s], rotation=90, va="center", ha="center",
             fontsize=5.6, color=style.GREY_DARK)

# legend for cores
leg = [Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="none",
              markeredgecolor=style.INK, markersize=4, label="cLHS calibration cores")]
fig.legend(handles=leg, loc="upper right", bbox_to_anchor=(0.988, 0.995),
           frameon=False, fontsize=6.2)
fig.text(0.075, 0.975, "Wall-to-wall topsoil predictions from the calibrated PINN-GNN",
         fontsize=8, fontweight="bold", va="top")

style.save(fig, "fig_maps")
