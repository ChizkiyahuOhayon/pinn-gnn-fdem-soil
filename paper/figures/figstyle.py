"""
figstyle.py — shared publication style for the UGent_v1 figure suite.

Palette: Okabe-Ito derived, CVD-validated (blue/vermilion pair delta-E > 90
under all CVD simulations, both >= 3:1 contrast on white). Greys carry the
neutral "baseline" class; identity there comes from axis labels, not hue.

Data provenance (all real, no fabrication)
  R_MAIN  = results_v4/e1_belgium_loo   headline LOO-CV accuracy + preds (corrected physics)
  R_LOSO  = results_v4/e2_belgium_loso  corrected cross-site LOSO
  R_STUDY = results_v3                   ablation / semisup / physics-dose / loso-reps
  R_ORIG  = results                      original (best-train-loss) protocol
  DATA    = data/ugent                   raw DUALEM surveys, sample + electrode locations
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt  # noqa: F401  (re-exported for scripts)

# ── palette ────────────────────────────────────────────────────────────────
BLUE      = "#0072B2"   # ours (PINN-GNN / SemiSup-GNN), Proefhoeve, LOO
SKY       = "#56B4E9"   # our family, secondary (PINN without GNN)
VERMILION = "#D55E00"   # Middelkerke, LOSO/transfer, negative accent
ORANGE    = "#E69F00"   # tertiary accent (used sparingly, always labelled)
TEAL      = "#009E73"   # physics / gain accent
GREY_DARK = "#4D4D4D"   # strongest baseline
GREY_MID  = "#9A9A9A"   # baselines
GREY_LITE = "#C8C8C8"   # de-emphasised baselines
INK       = "#1A1A1A"   # text
GRID      = "#E3E3E3"
PAPER     = "#F5F1E6"   # warm neutral panel fill (schematics)

TARGET_LABELS = {
    "vwc":   r"$\theta$ (m$^3$ m$^{-3}$)",
    "CEC":   "CEC (cmol$_{c}$ kg$^{-1}$)",
    "clay":  "Clay (%)",
    "bd":    r"$\rho_b$ (g cm$^{-3}$)",
    "iperm": r"$\varepsilon''$ (–)",
}
TARGET_SHORT = {
    "vwc": r"$\theta$", "CEC": "CEC", "clay": "Clay",
    "bd": r"$\rho_b$", "iperm": r"$\varepsilon''$",
}
TARGETS = ["vwc", "CEC", "clay", "bd", "iperm"]

MM = 1 / 25.4
W_FULL = 183 * MM     # double column
W_SINGLE = 89 * MM    # single column

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
R_MAIN = EXP / "results_v4" / "e1_belgium_loo"
R_LOSO = EXP / "results_v4" / "e2_belgium_loso"
R_STUDY = EXP / "results_v3"
R_ORIG = EXP / "results"
R_V5 = EXP / "results_v5"      # v2 sprint: full-field, rigor, search
DATA = ROOT / "data" / "ugent"

# aliases for reused v4 figure scripts
RESULTS = R_STUDY
RESULTS_V1 = R_ORIG


def apply():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.edgecolor": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.frameon": False,
        "axes.grid": False,
        "figure.dpi": 140,
    })


def panel_letter(ax, letter, dx=-0.02, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=8.5,
            fontweight="bold", va="bottom", ha="right")


def save(fig, stem):
    """Save vector PDF (rasterized layers baked at 600 dpi) + 600-dpi PNG."""
    out = Path(__file__).resolve().parent
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight", dpi=600)
    fig.savefig(out / f"{stem}.png", dpi=600, bbox_inches="tight")
    print(f"[saved] {stem}.pdf + {stem}.png (600 dpi)")
