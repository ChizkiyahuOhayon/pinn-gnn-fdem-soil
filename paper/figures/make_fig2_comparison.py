"""
Figure 2 — main LOO-CV comparison.

Contract
  Core conclusion: PINN-GNN outperforms all six baselines on four of five
  soil properties under leave-one-out cross-validation.
  Evidence chain: one horizontal-bar panel per target (small multiples,
  shared method order) so every method's R2 is readable without a legend
  of eight hues; colour encodes method class (ours / strongest baseline /
  other baselines), identity comes from the shared row labels.
  Archetype: quantitative grid.
"""
import json

import numpy as np

import figstyle as style
from figstyle import plt

style.apply()

metrics = json.load(open(style.R_MAIN / "metrics.json"))

ORDER = ["GradientBoosting", "RandomForest", "GPR", "MLP", "Ridge",
         "Poly-LS2", "PINN", "PINN-GNN"]
NICE = {"GradientBoosting": "Gradient boosting", "RandomForest": "Random forest",
        "GPR": "Gaussian process", "MLP": "MLP", "Ridge": "Ridge",
        "Poly-LS2": "Poly-LS2 (Mendoza 2025)",
        "PINN": "PINN (ours, no GNN)", "PINN-GNN": "PINN-GNN (ours)"}
COLOR = {m: style.GREY_LITE for m in ORDER}
COLOR["Poly-LS2"] = style.GREY_DARK
COLOR["PINN"] = style.SKY
COLOR["PINN-GNN"] = style.BLUE

CLIP = -0.62  # axis floor; more-negative bars are clipped and annotated

fig, axes = plt.subplots(1, 5, figsize=(style.W_FULL, 1.75), sharey=True)
fig.subplots_adjust(wspace=0.10, left=0.14, right=0.995, top=0.86, bottom=0.16)

y = np.arange(len(ORDER))
for k, (col, ax) in enumerate(zip(style.TARGETS, axes)):
    vals = np.array([metrics[m][col]["r2"] for m in ORDER])
    shown = np.clip(vals, CLIP, None)
    ax.barh(y, shown, height=0.62, color=[COLOR[m] for m in ORDER], zorder=3)
    ax.axvline(0, color=style.INK, lw=0.6, zorder=4)
    best = int(np.argmax(vals))
    for i, (v, s) in enumerate(zip(vals, shown)):
        if v < CLIP:  # clipped bar: annotate true value at the floor
            ax.annotate(f"{v:.2f}", (CLIP, i), xytext=(2, 0),
                        textcoords="offset points", va="center", ha="left",
                        fontsize=5.5, color=style.INK, zorder=5)
        elif ORDER[i] in ("PINN-GNN", "PINN", "Poly-LS2"):
            label = f"{v:.3f}" if v >= 0 else f"{v:.2f}"
            inside = v > 0.62  # long bar: label inside, white
            ax.annotate(label, (v if v > 0 else 0, i),
                        xytext=(-2 if inside else 2, 0),
                        textcoords="offset points", va="center",
                        ha="right" if inside else "left", fontsize=5.5,
                        color="white" if inside else style.INK,
                        fontweight="bold" if i == best else "normal", zorder=5)
    ax.set_title(style.TARGET_SHORT[col], pad=3)
    ax.set_xlim(CLIP, 1.0)
    ax.set_xticks([-0.5, 0, 0.5, 1.0])
    ax.set_xlabel(r"$R^2$ (LOO-CV)" if k == 2 else "")
    ax.tick_params(axis="y", length=0)
    for s in ("left",):
        ax.spines[s].set_visible(False)

axes[0].set_yticks(y, [NICE[m] for m in ORDER])
style.panel_letter(axes[0], "", dx=-0.4)

style.save(fig, "fig2_comparison")
