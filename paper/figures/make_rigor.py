"""
Rigor panel — defensibility experiments Mendoza et al. (2025) never reported.

a  Learning curve: mean LOO R^2 vs number of calibration cores (data efficiency;
   the model is already strong at n~35, rebutting "ML needs big data").
b  Spatial block cross-validation vs standard LOO, per target: even under
   leave-one-spatial-block-out (which removes short-range autocorrelation), the
   model holds most of its skill and the mean still beats the prior stochastic
   best (0.457).
c  Group-wise permutation importance: the physics-engineered depth-sensitivity
   ratio is the single most influential feature group.
d  Per-site LOO R^2: the pooled skill is carried by the between-site texture /
   salinity gradient; within the uniform coastal field the residual variance is
   genuinely harder — an honest limitation.

Sources: results_v5/rigor.json, results_v4/e1_belgium_loo/metrics.json.
"""
import json
import numpy as np
import figstyle as style
from figstyle import plt

style.apply()
BLUE, VER, TEAL, GD, GM, INK = (style.BLUE, style.VERMILION, style.TEAL,
                                style.GREY_DARK, style.GREY_MID, style.INK)

R = json.load(open(style.R_V5 / "rigor.json"))
E1 = json.load(open(style.R_MAIN / "metrics.json"))
T = ["vwc", "CEC", "clay", "bd", "iperm"]
TLAB = [r"$\theta$", "CEC", "Clay", r"$\rho_b$", r"$\varepsilon''$"]

fig = plt.figure(figsize=(style.W_FULL, style.W_FULL * 0.52))
gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.28,
                      left=0.075, right=0.975, top=0.93, bottom=0.09)

# ── a: learning curve ───────────────────────────────────────────────────────
axa = fig.add_subplot(gs[0, 0])
lc = R["learning_curve"]
ns = [lc[k]["n"] for k in lc] + [59]
mus = [lc[k]["mean"] for k in lc] + [float(np.mean([E1["PINN-GNN"][t]["r2"] for t in T]))]
sds = [lc[k]["std"] for k in lc] + [0.0]
axa.errorbar(ns, mus, yerr=sds, marker="o", ms=4, lw=1.4, color=BLUE,
             capsize=2, mfc="white", mec=BLUE, zorder=3)
axa.axhline(0.457, ls="--", lw=0.9, color=GD)
axa.text(24, 0.468, "prior stochastic best (0.457)", fontsize=5.6, color=GD)
axa.set_xlabel("number of calibration cores $n$")
axa.set_ylabel(r"mean LOO $R^2$")
axa.set_ylim(0.25, 0.66); axa.set_xlim(20, 62)
style.panel_letter(axa, "a", dx=-0.13, dy=1.03)

# ── b: spatial block CV vs LOO ───────────────────────────────────────────────
axb = fig.add_subplot(gs[0, 1])
loo = [E1["PINN-GNN"][t]["r2"] for t in T]
spa = [R["spatial_cv"]["r2"][t]["r2"] for t in T]
x = np.arange(len(T)); w = 0.38
axb.bar(x - w/2, loo, w, color=BLUE, label="LOO-CV", zorder=3)
axb.bar(x + w/2, spa, w, color=VER, label="spatial block CV", zorder=3)
axb.axhline(0, color=INK, lw=0.6)
axb.set_xticks(x); axb.set_xticklabels(TLAB)
axb.set_ylabel(r"$R^2$")
axb.legend(loc="upper left", fontsize=5.8, ncol=1)
mL, mS = np.mean(loo), np.mean(spa)
axb.text(0.98, 0.06, f"mean  LOO {mL:.2f} · block {mS:.2f}", transform=axb.transAxes,
         ha="right", fontsize=5.6, color=GD)
style.panel_letter(axb, "b", dx=-0.11, dy=1.03)

# ── c: permutation importance ────────────────────────────────────────────────
axc = fig.add_subplot(gs[1, 0])
pi = R["perm_importance"]["importance"]
RENAME = {"EM-QP (in-phase quad)": "EM quadrature (QP)",
          "EM-IP (in-phase)": "EM in-phase (IP)",
          "temp-corrected QP": "T-corrected QP",
          "context (depth/site)": "context (depth/site)",
          "depth-ratio": "depth-sensitivity ratio"}
items = sorted(pi.items(), key=lambda kv: kv[1]["mean"])
names = [RENAME.get(k, k) for k, _ in items]
vals = [v["mean"] for _, v in items]
errs = [v["std"] for _, v in items]
cols = [TEAL if ("ratio" in n or "corrected" in n) else GM for n in names]
yy = np.arange(len(names))
axc.barh(yy, vals, xerr=errs, color=cols, zorder=3,
         error_kw=dict(lw=0.7, ecolor=GD, capsize=2))
axc.set_yticks(yy); axc.set_yticklabels(names, fontsize=5.8)
axc.set_xlabel(r"importance  ($\Delta R^2$ when permuted)")
axc.text(0.97, 0.06, "teal = physics-engineered", transform=axc.transAxes,
         ha="right", fontsize=5.4, color=TEAL)
style.panel_letter(axc, "c", dx=-0.32, dy=1.03)

# ── d: per-site breakdown ────────────────────────────────────────────────────
axd = fig.add_subplot(gs[1, 1])
ps = R["per_site"]["pinngnn"]
mk = [ps["middelkerke"][t]["r2"] for t in T]
ph = [ps["proefhoeve"][t]["r2"] for t in T]
axd.bar(x - w/2, mk, w, color=style.SKY, label="Middelkerke (coastal)", zorder=3)
axd.bar(x + w/2, ph, w, color=BLUE, label="Proefhoeve (inland)", zorder=3)
axd.axhline(0, color=INK, lw=0.6)
axd.set_xticks(x); axd.set_xticklabels(TLAB)
axd.set_ylabel(r"within-site LOO $R^2$")
axd.legend(loc="lower left", fontsize=5.6)
axd.set_ylim(-0.35, 1.0)
style.panel_letter(axd, "d", dx=-0.11, dy=1.03)

style.save(fig, "fig_rigor")
