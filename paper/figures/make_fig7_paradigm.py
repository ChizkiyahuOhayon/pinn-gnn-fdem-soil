"""
fig7_paradigm.py — Filling the quantification gap of Mendoza Veirana et al.
(2024) on the same Belgian FDEM benchmark.

a  The three modelling paradigms as a capability ladder (mean LOO-CV R^2 over
   the five targets). Deterministic pedophysical inversion could not beat a
   mean predictor on water content (R^2 <= 0; Mendoza et al., 2025).
   Field-specific stochastic polynomial regression is the strongest prior
   approach but is single-target and physics-agnostic (reproduced here as
   Poly-LS2, mean R^2 0.46). PINN-GNN fuses a differentiable electromagnetic
   forward operator with spatial graph learning and predicts all five
   targets jointly (mean R^2 0.60).
b  Per-target R^2 gain of PINN-GNN over the reproduced stochastic method,
   the head-to-head that the prior study left open (multivariable, multi-
   target, machine-learning modelling was "not explored").

Real values: R^2 from results_v3/metrics.json; the deterministic bound and
the published theta score are the reported findings of the source study.
"""
import json
import numpy as np

import figstyle as style
from figstyle import plt

style.apply()

m = json.load(open(style.R_STUDY / "metrics.json"))
T = ["vwc", "CEC", "clay", "bd", "iperm"]
TLAB = [r"$\theta$", "CEC", "Clay", r"$\rho_b$", r"$\varepsilon''$"]
poly = np.array([m["Poly-LS2"][t]["r2"] for t in T])
ours = np.array([m["PINN-GNN"][t]["r2"] for t in T])

fig = plt.figure(figsize=(style.W_FULL, style.W_FULL * 0.36))
gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.32,
                      left=0.08, right=0.97, top=0.86, bottom=0.34)

# ── a: capability ladder ────────────────────────────────────────────────────
axa = fig.add_subplot(gs[0, 0])
vals = [-0.03, 0.457, 0.604]     # deterministic <=0 ; stochastic ; ours
names = ["Deterministic", "Stochastic", "PINN-GNN"]
cols = [style.GREY_MID, style.GREY_DARK, style.BLUE]
xpos = np.arange(3)
axa.axhline(0, color=style.INK, lw=0.7)
bars = axa.bar(xpos, vals, width=0.62, color=cols, zorder=3)
# hatch the deterministic bar (below/at mean predictor)
bars[0].set_hatch("////")
bars[0].set_edgecolor("white")
axa.text(0, -0.03 - 0.02, r"$R^2 \leq 0$", ha="center", va="top",
         fontsize=6.5, color=style.GREY_DARK)
for x, v in zip(xpos[1:], vals[1:]):
    axa.text(x, v + 0.015, f"{v:.2f}", ha="center", va="bottom",
             fontsize=7.5, fontweight="bold",
             color=style.BLUE if x == 2 else style.INK)
axa.set_xticks([])
axa.set_ylabel(r"mean $R^2$ over five targets (LOO-CV)")
axa.set_ylim(-0.15, 0.72)
axa.set_yticks([0, 0.2, 0.4, 0.6])
style.panel_letter(axa, "a", dx=-0.17, dy=1.04)
reqs = ["pedophysical\ninversion + ancillary\nsoil data; single target",
        "per-site sampling;\nsingle target;\nno physics",
        "physics + spatial +\nmulti-target in one\nlabel-efficient model"]
for x, nm, rq, c in zip(xpos, names, reqs, cols):
    axa.text(x, -0.205, nm, ha="center", va="top", fontsize=7,
             fontweight="bold", color=(style.BLUE if nm == "PINN-GNN" else style.INK),
             transform=axa.transData, clip_on=False)
    axa.text(x, -0.29, rq, ha="center", va="top", fontsize=5.2,
             color=style.GREY_DARK, transform=axa.transData, clip_on=False)
axa.annotate("", xy=(2, 0.63), xytext=(0.2, 0.02),
             arrowprops=dict(arrowstyle="-|>", color=style.TEAL, lw=1.3,
                             connectionstyle="arc3,rad=-0.20"))
axa.text(0.72, 0.60, "closing the\nquantification gap", color=style.TEAL,
         fontsize=6, ha="center", style="italic")

# ── b: per-target gain over the stochastic method ──────────────────────────
axb = fig.add_subplot(gs[0, 1])
d = ours - poly
xt = np.arange(len(T))
axb.axhline(0, color=style.INK, lw=0.7)
axb.bar(xt, d, width=0.6, color=style.TEAL, zorder=3)
for x, dv, ov, pv in zip(xt, d, ours, poly):
    axb.text(x, dv + 0.006, f"+{dv:.2f}", ha="center", va="bottom",
             fontsize=6.2, color=style.INK)
axb.set_xticks(xt)
axb.set_xticklabels(TLAB, fontsize=7.5)
axb.set_ylabel(r"$\Delta R^2$: PINN-GNN $-$ stochastic")
axb.set_ylim(0, max(d) * 1.25)
style.panel_letter(axb, "b", dx=-0.12, dy=1.06)
axb.text(0.02, 0.94,
         "prior best $\\theta$: $R^2=0.31$ (Mendoza et al., 2025)",
         transform=axb.transAxes, fontsize=5.6, color=style.GREY_DARK,
         va="top")

style.save(fig, "fig7_paradigm")
