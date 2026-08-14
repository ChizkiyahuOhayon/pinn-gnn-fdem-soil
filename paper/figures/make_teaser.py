"""
Hero teaser (page-1, full column width): the end-to-end PINN-GNN pipeline.

Left-to-right flow with REAL data thumbnails bookending the schematic:
  (i)  dense 6-coil DUALEM FDEM survey  ->  (ii) physics-informed features
  ->  (iii) PINN-GNN: local MLP  ||  spatial GCN over a k-NN sample graph
  ->  (iv) differentiable Fu-Maxwell-LIN physics loop (log-conductivity residual)
  ->  (v)  five soil properties  ->  (vi) wall-to-wall maps.

Thumbnails (i) and (vi) are rendered from the real survey / real full-field
predictions, so the teaser is data-grounded rather than a pure cartoon.
"""
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import figstyle as style
from figstyle import plt

style.apply()
BLUE, SKY, VER, TEAL = style.BLUE, style.SKY, style.VERMILION, style.TEAL
GD, GM, GL, INK = style.GREY_DARK, style.GREY_MID, style.GREY_LITE, style.INK
FILL_BLUE, FILL_SKY, FILL_GREY = "#E3EEF6", "#EDF6FC", "#F2F2F0"
FILL_VER, FILL_TEAL = "#FBEDE4", "#E1F3EC"

fig = plt.figure(figsize=(style.W_FULL, style.W_FULL * 0.345))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 34.5); ax.axis("off")


def box(x, y, w, h, text, fc, ec, fs=6.0, lw=0.9, weight="normal", tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0.3,rounding_size=0.8",
                 fc=fc, ec=ec, lw=lw, zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, zorder=4, linespacing=1.3, fontweight=weight)


def arrow(p0, p1, color=GD, lw=1.3, ls="-", rad=0.0, sc=8):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", ls=ls, mutation_scale=sc,
                 color=color, lw=lw, zorder=2, connectionstyle=f"arc3,rad={rad}"))


def stage(x, letter, title):
    ax.text(x, 33.8, letter, fontsize=8, fontweight="bold", va="top", color=INK)
    ax.text(x + 2.1, 33.7, title, fontsize=6.4, va="top", color=GD)


# ───────────────────── (i) survey data thumbnail (real) ─────────────────────
stage(0.5, "a", "6-coil FDEM survey")
axsv = fig.add_axes([0.045, 0.28, 0.125, 0.42])
em = pd.read_csv(style.DATA / "middelkerke_421S_raw.csv")
sub = em.iloc[::6]
axsv.scatter(sub["x"] - em["x"].min(), sub["y"] - em["y"].min(),
             c=sub["HCP2QP"], s=0.6, cmap="YlGnBu", rasterized=True, linewidths=0)
axsv.set_aspect("equal"); axsv.axis("off")
ax.text(11.5, 5.6, "~30k soundings\n12 channels (QP+IP)\nHCP + PRP, 3 depths",
        ha="center", va="top", fontsize=5.4, color=GD, linespacing=1.25)
ax.text(11.5, 32.0, "Middelkerke · Proefhoeve", ha="center", fontsize=5.4,
        color=INK, style="italic")

# ───────────────────── (ii) features ─────────────────────
stage(24, "b", "Physics-informed features")
box(24, 12.5, 15.5, 15.0,
    "24-D input\n\n12 EM channels\n+ depth-sensitivity\n   ratios (McNeill)\n+ T-corrected QP\n+ site / depth context",
    FILL_GREY, GM, fs=5.6)

# ───────────────────── (iii) PINN-GNN core ─────────────────────
stage(43.5, "c", "PINN-GNN")
box(43.5, 3.5, 21.5, 30.0, "", "white", BLUE, lw=1.3)
ax.text(54.2, 31.7, "PINN-GNN", ha="center", fontsize=7.2, fontweight="bold", color=BLUE)
box(45.2, 22.0, 18.1, 7.4, "Local MLP\n(4 layers, per-sounding)", FILL_SKY, SKY, fs=5.7)
box(45.2, 12.8, 18.1, 7.4, "Spatial GCN\n(k-NN graph, k=5)", FILL_BLUE, BLUE, fs=5.7)
# tiny graph glyph inside the GCN box
gx, gy = np.array([47, 49.5, 52, 48.3, 50.8]), np.array([14.0, 15.4, 14.2, 16.5, 16.6])
for i in range(len(gx)):
    for j in range(i + 1, len(gx)):
        if (gx[i]-gx[j])**2 + (gy[i]-gy[j])**2 < 8:
            ax.plot([gx[i], gx[j]], [gy[i], gy[j]], color=BLUE, lw=0.4, zorder=4)
ax.scatter(gx, gy, s=5, color=BLUE, zorder=5)
box(45.2, 5.2, 18.1, 5.6, r"concat $\rightarrow$ linear head", "white", GD, fs=5.7)
arrow((54.2, 22.0), (54.2, 20.5), BLUE, lw=1.0)
arrow((54.2, 12.8), (54.2, 10.8), BLUE, lw=1.0)

# ───────────────────── (iv) differentiable physics loop ─────────────────────
stage(66.5, "d", "Differentiable physics")
box(66.5, 12.5, 16.5, 15.0,
    r"Fu mixing model""\n"r"$\downarrow$""\n""Maxwell 1-D""\n""forward (Wait)""\n"r"$\downarrow$""\n""McNeill LIN""\n"r"$\downarrow$""\n"r"log-$\sigma$ residual",
    FILL_TEAL, TEAL, fs=5.5)
# feedback loop arrow physics -> network (the "physics-informed" signal)
arrow((66.5, 25.0), (65.0, 27.5), TEAL, lw=1.2, rad=0.35)
ax.text(66.0, 30.2, "physics-consistency loss", ha="center", fontsize=5.2,
        color=TEAL, style="italic")
arrow((74.8, 12.5), (74.8, 9.0), TEAL, lw=1.0)
ax.text(74.8, 7.8, "vs. measured\napparent EC$_a$", ha="center", va="top",
        fontsize=5.0, color=GD, linespacing=1.2)

# ───────────────────── (v) properties ─────────────────────
stage(82.4, "e", "Properties")
props = [r"$\theta$", "CEC", "clay", r"$\rho_b$", r"$\varepsilon''$"]
PALE_YELLOW = "#FBF2CC"   # soft light-yellow fill for the property boxes
for i, p in enumerate(props):
    yy = 27.0 - i * 4.4
    box(83.4, yy, 6.4, 3.6, p, PALE_YELLOW, INK, fs=6.2, lw=0.7)

# ───────────────────── (vi) maps thumbnail (real) ─────────────────────
stage(92.4, "f", "Maps")
axm = fig.add_axes([0.918, 0.30, 0.072, 0.40])
d = np.load(style.R_V5 / "fullfield_middelkerke.npz")
axm.scatter(d["x"] - d["x"].min(), d["y"] - d["y"].min(), c=d["mean_clay"],
            s=0.7, cmap="viridis", rasterized=True, linewidths=0)
axm.set_aspect("equal"); axm.axis("off")

# ───────────────────── connecting arrows between stages ─────────────────────
arrow((18.3, 20), (23.6, 20), GD)          # survey -> features
arrow((39.6, 20), (43.1, 20), GD)          # features -> model
arrow((65.2, 20), (66.1, 20), TEAL, ls=(0, (2, 1.5)))  # model <-> physics (train)
arrow((82.1, 20), (83.0, 20), GD)          # physics/model -> properties
arrow((90.0, 20), (91.4, 20), GD)          # properties -> maps
ax.text(41.6, 21.6, "train", fontsize=4.8, color=GD, ha="center")

style.save(fig, "fig_teaser")
