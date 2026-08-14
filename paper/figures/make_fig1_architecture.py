"""
Figure 3 - PINN-GNN architecture schematic (teacher-palette restyle).

Design goals for this revision:
  * soft pastel grouping regions in the style of the reference paper
    (cream = data/features, blue = network, coral = physics);
  * strictly orthogonal connectors (horizontal / vertical elbows, no curves);
  * every label sits comfortably inside its box.
"""
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import figstyle as style
from figstyle import plt

style.apply()
INK, GD, GM = style.INK, style.GREY_DARK, style.GREY_MID

# ---- teacher-inspired palette -------------------------------------------------
CREAM_BG, CREAM_ED = "#FCF3DA", "#CBA24C"      # data / features zone
BLUE_BG,  BLUE_ED  = "#E7EEF8", "#3F79B4"      # network zone
CORAL_BG, CORAL_ED = "#FBE7E0", "#CE6E5B"      # physics zone
BOX_CREAM, BOX_BLUE, BOX_CORAL = "#FFFDF4", "#F4F8FD", "#FFF6F2"
LAV, LAV_ED, ORANGE = "#ECE4F3", "#9B84B6", "#E1912F"
ARR = r"$\rightarrow$"

fig, ax = plt.subplots(figsize=(style.W_FULL, style.W_FULL * 0.48))
ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")


def zone(x, y, w, h, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0.2,rounding_size=1.4",
                 fc=fc, ec=ec, lw=1.0, zorder=0, alpha=0.92))


def box(x, y, w, h, text, fc, ec, fs=5.6, lw=0.9, weight="normal", tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle="round,pad=0.25,rounding_size=0.6",
                 fc=fc, ec=ec, lw=lw, zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, zorder=4, linespacing=1.3, fontweight=weight)


def conn(p0, p1, color=GD, lw=1.1, a=None, b=None, ls="-", arrow=True):
    """Orthogonal connector. a,b = leave/arrive angles (deg); None = straight."""
    cs = "arc3,rad=0" if a is None else f"angle,angleA={a},angleB={b},rad=0"
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>" if arrow else "-",
                 mutation_scale=8, color=color, lw=lw, ls=ls, zorder=2,
                 connectionstyle=cs, shrinkA=0, shrinkB=0))


def header(x, letter, title):
    ax.text(x, 42.8, letter, fontsize=8.5, fontweight="bold", va="top")
    ax.text(x + 2.4, 42.65, title, fontsize=7, va="top", color=GD)


# ============================ zones ============================
zone(1.0, 2.5, 30.5, 38.2, CREAM_BG, CREAM_ED)
zone(33.5, 2.5, 30.5, 38.2, BLUE_BG, BLUE_ED)
zone(66.0, 2.5, 33.0, 38.2, CORAL_BG, CORAL_ED)
header(2.0, "a", "Data and features")
header(34.5, "b", "Two-pathway network")
header(67.0, "c", "Differentiable physics-consistency loss")

# ===================== (a) data and features =====================
box(2.6, 33.2, 13.0, 5.4, "Middelkerke · Site 1\nsaline coastal\nDUALEM-421S",
    BOX_CREAM, CREAM_ED, fs=5.3)
box(16.8, 33.2, 13.0, 5.4, "Proefhoeve · Site 2\nfreshwater inland\nDUALEM-21HS",
    BOX_CREAM, CREAM_ED, fs=5.3)
box(8.0, 26.8, 16.5, 4.4, "12 EM channels\n6 QP + 6 IP  ·  9 kHz", "white", GM)
# sites -> EM (vertical drops into a merge bus)
conn((9.1, 33.2), (9.1, 32.0), arrow=False)
conn((23.3, 33.2), (23.3, 32.0), arrow=False)
conn((9.1, 32.0), (23.3, 32.0), arrow=False)
conn((16.25, 32.0), (16.25, 31.2))
box(6.0, 20.4, 20.5, 4.6,
    "physics-informed features\n2 ratios $C_5/C_1$ · T-corrected QP · context",
    BOX_BLUE, style.SKY, fs=5.3)
conn((16.25, 26.8), (16.25, 25.0))
box(8.0, 14.6, 16.5, 3.8, r"$\mathbf{x}\in\mathbb{R}^{24}$  (standardised)",
    "white", BLUE_ED, fs=6.0)
conn((16.25, 20.4), (16.25, 18.4))
# supervision + unlabeled sources
box(2.6, 4.2, 13.5, 7.4,
    "59 labelled pairs\n15 cLHS cores ×\n2 depths × 2 sites\n"
    "$\\theta$, CEC, clay, $\\rho_b$, $\\varepsilon''$", "white", GD, fs=5.3)
box(17.4, 4.2, 12.1, 7.4,
    "~57k unlabeled\ntransect points\n" + ARR + " 728 graph\nnodes (thinned)",
    LAV, LAV_ED, fs=5.3, tc=GD)

# ===================== (b) two-pathway network =====================
ax.text(48.7, 38.9, "leakage-free inductive LOO-CV:\nthe held-out node uses "
        "training neighbours only", fontsize=5.0, color=GD, ha="center",
        style="italic")
box(35.0, 29.6, 17.0, 6.0, "local MLP\n4 layers · width 192\nLayerNorm · GELU "
    + ARR + " 96-d", BOX_BLUE, BLUE_ED, fs=5.4)
box(35.0, 13.0, 17.0, 6.0, "spatial GCN\n$k$-NN graph ($k{=}5$, $\\leq$200 m)\n"
    "2 layers " + ARR + " 64-d", BOX_BLUE, BLUE_ED, fs=5.4)
box(54.8, 21.2, 8.4, 6.2, "fuse\n96 $\\|$ 64\nlinear head", "white", GM, fs=5.4)
# x -> junction -> both pathways (orthogonal)
conn((24.5, 16.5), (34.2, 16.5), arrow=False)
conn((34.2, 16.5), (35.0, 16.5))                       # -> GCN (within its left edge)
conn((34.2, 16.5), (34.2, 32.6), arrow=False)
conn((34.2, 32.6), (35.0, 32.6))                       # -> MLP
# unlabeled -> GCN (dashed)
conn((29.5, 7.9), (35.5, 7.9), arrow=False, color=GM, ls=(0, (2.4, 1.6)))
conn((35.5, 7.9), (35.5, 13.0), color=GM, ls=(0, (2.4, 1.6)))
# pathways -> fuse
conn((52.0, 32.6), (58.0, 27.4), a=0, b=90)
conn((52.0, 16.0), (58.0, 21.2), a=0, b=-90)

# ===================== (c) differentiable physics =====================
box(66.6, 34.0, 14.5, 4.4, "$\\hat{\\mathbf{y}}$: $\\theta$, CEC, clay, "
    "$\\rho_b$, $\\varepsilon''$", "white", BLUE_ED, fs=5.7, weight="bold")
conn((59.0, 27.4), (66.6, 36.2), a=90, b=180)          # fuse -> y-hat
box(83.0, 34.0, 14.5, 4.4, "Fu (2021) mixing\n$\\sigma_b(\\theta,c,\\rho_b,"
    "\\sigma_w)$", BOX_CORAL, CORAL_ED, fs=5.4)
conn((81.1, 36.2), (83.0, 36.2))                       # y-hat -> Fu
box(83.0, 27.6, 14.5, 4.4, "Maxwell 1-D forward\n(Wait 1982) " + ARR + " QP",
    BOX_CORAL, CORAL_ED, fs=5.4)
box(83.0, 21.2, 14.5, 4.4, "McNeill LIN " + ARR + " EC$_a^{\\mathrm{pred}}$",
    BOX_CORAL, CORAL_ED, fs=5.4)
box(83.0, 14.4, 14.5, 4.6, "log-space residual\n$(\\log$EC$_a^{\\mathrm{pred}}"
    "-\\log$EC$_a^{\\mathrm{obs}})^2$", "white", CORAL_ED, fs=5.4)
conn((90.25, 34.0), (90.25, 32.0))                     # Fu -> Maxwell
conn((90.25, 27.6), (90.25, 25.6))                     # Maxwell -> LIN
conn((90.25, 21.2), (90.25, 19.0))                     # LIN -> residual
# measured EC_a compared at the residual
box(67.3, 21.2, 12.8, 4.4, "measured EC$_a$\nLIN of observed QP", "white", GM,
    fs=5.3, tc=GD)
conn((73.7, 21.2), (83.0, 16.7), a=-90, b=180)         # measured -> residual
# total loss
box(69.5, 4.6, 28.0, 5.2,
    r"$\mathcal{L}=\mathcal{L}_{\mathrm{data}}"
    r"+\lambda_{\mathrm{fu}}\,\mathcal{L}_{\mathrm{fu}}$   "
    "(checkpoints on\ninner validation)", "white", INK, fs=5.8)
conn((90.25, 14.4), (90.25, 9.8))                      # residual -> loss

# feedback: loss trains the network (orthogonal, dashed, along the bottom gutter)
conn((69.5, 6.6), (37.0, 6.6), arrow=False, color=ORANGE, lw=1.1, ls=(0, (3, 1.6)))
conn((37.0, 6.6), (37.0, 13.0), color=ORANGE, lw=1.1, ls=(0, (3, 1.6)))
ax.text(53.0, 7.5, "physics-consistency loss  (trains the network)",
        fontsize=5.3, color=ORANGE, ha="center", style="italic")

style.save(fig, "fig1_architecture")
