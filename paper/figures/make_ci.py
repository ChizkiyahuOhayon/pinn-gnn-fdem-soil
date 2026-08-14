"""
Statistical rigor: bootstrap R^2 confidence intervals and uncertainty
calibration (referee concerns R2-M1, R2-M3).

a  Per-target LOO R^2 with 95% paired-bootstrap CI (5000 resamples of the 59
   samples) for PINN-GNN vs the strongest prior method Poly-LS2; separation
   whose CI excludes zero is a significant improvement.
b  Reliability: empirical coverage of Gaussian deep-ensemble predictive
   intervals versus nominal level, per target; the 1:1 line is perfect
   calibration, below it is over-confidence.

Source: results_v5/ci.json (real bootstrap + coverage).
"""
import json
import numpy as np
import figstyle as style
from figstyle import plt

style.apply()
BLUE, VER, GD, GM, INK = style.BLUE, style.VERMILION, style.GREY_DARK, style.GREY_MID, style.INK
ci = json.load(open(style.R_V5 / "ci.json"))
T = ["vwc", "CEC", "clay", "bd", "iperm"]
TLAB = [r"$\theta$", "CEC", "Clay", r"$\rho_b$", r"$\varepsilon''$", "mean"]
ORDER = T + ["mean"]

fig = plt.figure(figsize=(style.W_FULL, style.W_FULL * 0.30))
gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.26,
                      left=0.07, right=0.975, top=0.9, bottom=0.16)

# ── a: R2 with bootstrap CI, PINN-GNN vs Poly-LS2 ───────────────────────────
axa = fig.add_subplot(gs[0, 0])
x = np.arange(len(ORDER))
g = np.array([ci["r2"][t]["point"] for t in ORDER])
glo = np.array([ci["r2"][t]["lo"] for t in ORDER])
ghi = np.array([ci["r2"][t]["hi"] for t in ORDER])
# Poly-LS2 point R2 (from delta): poly = gnn - delta
d = np.array([ci["delta_vs_poly"][t]["point"] for t in ORDER])
poly = g - d
axa.errorbar(x - 0.12, g, yerr=[g - glo, ghi - g], fmt="o", ms=4, color=BLUE,
             capsize=2.5, lw=1.2, label="PINN-GNN (95% CI)", zorder=4)
axa.scatter(x + 0.12, poly, marker="s", s=18, color=GM,
            label="Poly-LS2 (point)", zorder=3)
axa.axhline(0, color=INK, lw=0.6)
axa.set_xticks(x); axa.set_xticklabels(TLAB)
axa.set_ylabel(r"LOO $R^2$")
axa.legend(loc="lower right", fontsize=6)
style.panel_letter(axa, "a", dx=-0.09, dy=1.03)
# annotate P(dR2>0) for mean
pm = ci["delta_vs_poly"]["mean"]
axa.text(0.02, 0.05, f"mean $\\Delta R^2$={pm['point']:+.2f} "
         f"[{pm['lo']:+.2f}, {pm['hi']:+.2f}], P($\\Delta>0$)={pm['p_gt0']:.2f}",
         transform=axa.transAxes, fontsize=5.6, color=GD)

# ── b: coverage reliability ─────────────────────────────────────────────────
axb = fig.add_subplot(gs[0, 1])
nom = [0.50, 0.80, 0.90, 0.95]
axb.plot([0.4, 1.0], [0.4, 1.0], ls="--", color=INK, lw=0.8, zorder=1)
cmap = [style.BLUE, style.VERMILION, style.TEAL, style.ORANGE, style.GREY_DARK]
for t, c, lab in zip(T, cmap, [r"$\theta$", "CEC", "Clay", r"$\rho_b$", r"$\varepsilon''$"]):
    emp = [ci["coverage"][t][str(int(n*100))] for n in nom]
    axb.plot(nom, emp, marker="o", ms=3, lw=1.1, color=c, label=lab, zorder=3)
axb.set_xlabel("nominal coverage"); axb.set_ylabel("empirical coverage")
axb.set_xlim(0.45, 1.0); axb.set_ylim(0.2, 1.02)
axb.legend(loc="upper left", fontsize=5.6, ncol=2, columnspacing=1.0)
axb.text(0.97, 0.06, "below 1:1 = over-confident", transform=axb.transAxes,
         ha="right", fontsize=5.4, color=GD, style="italic")
style.panel_letter(axb, "b", dx=-0.13, dy=1.03)

style.save(fig, "fig_ci")
