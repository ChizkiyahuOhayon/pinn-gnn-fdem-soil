"""style.py — shared figure style for the CEA_v1 manuscript.

Times New Roman text and STIX mathematics, to match the elsarticle body and the
reference figures we follow; a muted palette in which PINN-GNN is the only
saturated colour and baselines are greys. Every figure is saved as a vector PDF
(raster layers such as survey maps baked at 600 dpi) plus a PNG preview.

All numbers come from experiments/cea_v1 (scripts/run_*.py); nothing is typed in.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt  # noqa: F401  (re-exported)
import numpy as np

# ── palette ────────────────────────────────────────────────────────────────
OURS = "#2E6F9E"        # PINN-GNN
OURS_LIGHT = "#9CC3DF"  # PINN-GNN ablations
MENDOZA = "#C0763F"     # Mendoza et al. (2025)
TABPFN = "#5E8C6A"      # tabular foundation model family
GREY_DARK = "#555555"
GREY_MID = "#9A9A9A"
GREY_LITE = "#CFCFCF"
INK = "#1A1A1A"
GRID = "#E6E6E6"
FIELD = {"middelkerke": "#B4623C", "proefhoeve": "#3B6E93"}
FIELD_NAME = {"middelkerke": "Middelkerke", "proefhoeve": "Proefhoeve"}

TARGETS = ["vwc", "CEC", "clay", "bd", "ecw"]
SHORT = {"vwc": r"$\theta$", "CEC": "CEC", "clay": "Clay", "bd": r"$\rho_b$", "ecw": r"EC$_w$"}
UNIT = {"vwc": r"m$^3$ m$^{-3}$", "CEC": r"cmol$_c$ kg$^{-1}$", "clay": "%",
        "bd": r"g cm$^{-3}$", "ecw": r"S m$^{-1}$"}
LABEL = {t: f"{SHORT[t]} ({UNIT[t]})" for t in TARGETS}

MM = 1 / 25.4
W_FULL = 180 * MM     # elsarticle 5p text width
W_COL = 88 * MM       # one column

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pinngnn").is_dir())
EXP = ROOT / "experiments" / "cea_v1"
DATA = ROOT / "data" / "ugent"
OUT = Path(__file__).resolve().parent


def apply():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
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
        "figure.dpi": 150,
    })


def letter(ax, s, dx=-0.02, dy=1.03):
    ax.text(dx, dy, f"({s})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def save(fig, stem, dpi=600):
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", dpi=dpi)
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight", dpi=300)
    print(f"[saved] {stem}.pdf/.png")


def load_split_preds(protocol, method, tag=""):
    """(preds, tests) lists saved by scripts/run_benchmark.py."""
    f = np.load(EXP / protocol / f"{method.replace(' ', '_').replace('/', '-')}{tag}.npz", allow_pickle=True)
    preds = [np.asarray(p, dtype=float).reshape(-1, 5) for p in f["pred"]]
    tests = [np.asarray(t, dtype=int).ravel() for t in f["test"]]
    return preds, tests
