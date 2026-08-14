"""
Figure 4 — training protocol versus physics constraint.

Contract
  Core conclusion: validation-based checkpoint selection improves both
  regimes more than the physics loss does, and absorbs the transfer
  benefit the physics loss provides under the original protocol.
  Evidence chain: (a) hero, LOSO mean R2 +/- sd over 5 repetitions vs
  lambda under both protocols; (b) LOO vs lambda under both protocols;
  (c) protocol effect at lambda=0 in both regimes.
  Archetype: quantitative grid with hero panel.
"""
import json

import numpy as np

import figstyle as style
from figstyle import plt

style.apply()

reps = json.load(open(style.RESULTS / "loso_reps.json"))
ps_v1 = json.load(open(style.RESULTS_V1 / "physics_study.json"))
ps_v3 = json.load(open(style.RESULTS / "physics_study.json"))

LAMS_R = ["0.0", "0.01", "0.05", "0.1", "0.3"]
LAMS_L = ["0", "0.01", "0.05", "0.1", "0.3", "1"]

C_TRAIN = style.GREY_DARK
C_VAL = style.BLUE

fig = plt.figure(figsize=(style.W_FULL, 2.15))
gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.1, 0.75],
                      wspace=0.45, left=0.07, right=0.99, top=0.90,
                      bottom=0.20)

# ── (a) hero: LOSO with repetition error bars ─────────────────────────────
ax = fig.add_subplot(gs[0])
x = np.arange(len(LAMS_R))
for sel, color, name, dy in (("train", C_TRAIN, "original protocol", -12),
                             ("val", C_VAL, "validation selection", 10)):
    mu = np.array([np.mean([r["meanR2"] for r in reps[f"{sel}_lam{l}"]])
                   for l in LAMS_R])
    sd = np.array([np.std([r["meanR2"] for r in reps[f"{sel}_lam{l}"]])
                   for l in LAMS_R])
    ax.fill_between(x, mu - sd, mu + sd, color=color, alpha=0.15, lw=0)
    ax.plot(x, mu, "-o" if sel == "val" else "-s", color=color, ms=3.5,
            lw=1.2, zorder=3)
    ax.annotate(name, (x[2], mu[2]), xytext=(0, dy),
                textcoords="offset points", color=color, fontsize=6.5,
                ha="center", va="bottom" if dy > 0 else "top")
ax.set_xticks(x, ["0", "0.01", "0.05", "0.1", "0.3"])
ax.set_xlabel(r"physics-loss weight  $\lambda_{\mathrm{fu}}$")
ax.set_ylabel(r"LOSO mean $R^2$  (5 reps, $\pm$sd)")
ax.set_ylim(-0.85, -0.28)
style.panel_letter(ax, "a", dx=-0.15)

# ── (b) LOO vs lambda under both protocols ────────────────────────────────
ax = fig.add_subplot(gs[1])
xl = np.arange(len(LAMS_L))
loo_v1 = [ps_v1[f"fixed_lam{l}_LOO"]["meanR2"] for l in LAMS_L]
loo_v3 = [ps_v3[f"fixed_lam{l}_LOO"]["meanR2"] for l in LAMS_L]
ax.axhline(0, color=style.GRID, lw=0.8)
ax.plot(xl, loo_v1, "-s", color=C_TRAIN, ms=3.5, lw=1.2, zorder=3)
ax.plot(xl, loo_v3, "-o", color=C_VAL, ms=3.5, lw=1.2, zorder=3)
ax.annotate("validation selection", (xl[1], loo_v3[1]), xytext=(6, 7),
            textcoords="offset points", color=C_VAL, fontsize=6.5,
            ha="left")
ax.annotate("original protocol", (xl[1], loo_v1[1]), xytext=(6, -12),
            textcoords="offset points", color=C_TRAIN, fontsize=6.5,
            ha="left")
ax.set_xticks(xl, LAMS_L)
ax.set_xlabel(r"physics-loss weight  $\lambda_{\mathrm{fu}}$")
ax.set_ylabel(r"LOO mean $R^2$")
ax.set_ylim(-0.55, 0.78)
style.panel_letter(ax, "b", dx=-0.17)

# ── (c) protocol effect at lambda = 0 ─────────────────────────────────────
ax = fig.add_subplot(gs[2])
loo_pair = (loo_v1[0], loo_v3[0])
loso_pair = (np.mean([r["meanR2"] for r in reps["train_lam0.0"]]),
             np.mean([r["meanR2"] for r in reps["val_lam0.0"]]))
xb = np.arange(2)
w = 0.32
ax.axhline(0, color=style.INK, lw=0.6, zorder=4)
ax.bar(xb - w / 2, [loo_pair[0], loso_pair[0]], w, color=C_TRAIN,
       label="original", zorder=3)
ax.bar(xb + w / 2, [loo_pair[1], loso_pair[1]], w, color=C_VAL,
       label="val. selection", zorder=3)
for xi, v in [(xb[0] - w / 2, loo_pair[0]), (xb[0] + w / 2, loo_pair[1]),
              (xb[1] - w / 2, loso_pair[0]), (xb[1] + w / 2, loso_pair[1])]:
    ax.annotate(f"{v:+.2f}", (xi, v), xytext=(0, 3 if v > 0 else -9),
                textcoords="offset points", ha="center", fontsize=5.5)
ax.set_xticks(xb, ["LOO", "LOSO"])
ax.set_ylabel(r"mean $R^2$  ($\lambda_{\mathrm{fu}}=0$)")
ax.set_ylim(-0.9, 0.9)
ax.legend(loc="upper right", bbox_to_anchor=(1.10, 1.16), handlelength=1.0,
          handletextpad=0.4, fontsize=6)
style.panel_letter(ax, "c", dx=-0.30)

style.save(fig, "fig4_physics")
