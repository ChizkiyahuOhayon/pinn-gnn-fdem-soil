"""
Figure 5 — component analysis: ablation, semi-supervision, physics pretraining.

Contract
  Core conclusion: physics-informed features and cross-site pooling are
  essential, the semi-supervised transect graph gives a modest real gain,
  and physics pretraining gives no gain at a fair training budget.
  Evidence chain: (a) ablation heatmap (8 variants x 5 targets);
  (b) semi-supervised GNN vs same-budget supervised models; (c) low-data
  learning curve, cold vs physics-pretrained warm start.
  Archetype: quantitative grid.
"""
import json

import matplotlib.colors as mcolors
import numpy as np

import figstyle as style
from figstyle import plt

style.apply()

ab = json.load(open(style.RESULTS / "ablation.json"))
ss = json.load(open(style.RESULTS / "semisup.json"))
# low-data pretraining study was run under the original protocol
ld = json.load(open(style.RESULTS_V1 / "lowdata.json"))

fig = plt.figure(figsize=(style.W_FULL, 2.35))
gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.05, 0.95],
                      wspace=0.50, left=0.14, right=0.985, top=0.88, bottom=0.19)

# ── (a) ablation heatmap ──────────────────────────────────────────────────
VAR = ["A0_PINN_full", "A1_no_physloss", "A2_no_tempcorr", "A3_no_ratio",
       "A4_raw_em", "A5_site1", "A6_site2", "A7_PINN_GNN"]
VNICE = {"A0_PINN_full": "A0  PINN, full features",
         "A1_no_physloss": "A1  – physics loss",
         "A2_no_tempcorr": "A2  – temperature corr.",
         "A3_no_ratio": "A3  – depth ratios",
         "A4_raw_em": "A4  raw EM only",
         "A5_site1": "A5  Site 1 only†",
         "A6_site2": "A6  Site 2 only†",
         "A7_PINN_GNN": "A7  PINN-GNN"}
M = np.array([[ab[v][c]["r2"] for c in style.TARGETS] for v in VAR])

ax = fig.add_subplot(gs[0])
cmap = mcolors.LinearSegmentedColormap.from_list(
    "div", [style.VERMILION, "#F6E8E0", "#F2F2F0", "#DFEAF2", style.BLUE])
norm = mcolors.TwoSlopeNorm(vmin=-1.2, vcenter=0.0, vmax=1.0)
ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]
        ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=5.8,
                color="white" if abs(v) > 0.75 else style.INK)
ax.set_xticks(range(5), [style.TARGET_SHORT[c] for c in style.TARGETS])
ax.set_yticks(range(len(VAR)), [VNICE[v] for v in VAR], fontsize=6)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title(r"ablation: $R^2$ (LOO-CV, $M{=}3$)", pad=4)
style.panel_letter(ax, "a", dx=-0.52)

# ── (b) semi-supervised transect graph ────────────────────────────────────
ax = fig.add_subplot(gs[1])
models = ["PINN", "PINN-GNN", "SemiSup-GNN"]
colors = {"PINN": style.GREY_MID, "PINN-GNN": style.SKY, "SemiSup-GNN": style.BLUE}
cats = style.TARGETS + ["mean"]
xg = np.arange(len(cats))
w = 0.26
for k, m in enumerate(models):
    vals = [ss[m][c]["r2"] for c in style.TARGETS]
    vals.append(float(np.mean(vals)))
    ax.bar(xg + (k - 1) * w, vals, w, color=colors[m], label=m, zorder=3)
ax.axhline(0, color=style.INK, lw=0.6)
ax.set_xticks(xg, [style.TARGET_SHORT[c] for c in style.TARGETS] + ["mean"])
ax.set_ylabel(r"$R^2$ (LOO-CV)")
ax.set_ylim(0, 1.0)
ax.legend(loc="upper right", bbox_to_anchor=(1.02, 1.16), handlelength=1.0,
          handletextpad=0.4, fontsize=6)
# highlight the clay gain (SemiSup vs labelled-only graph)
j = style.TARGETS.index("clay")
d_clay = ss["SemiSup-GNN"]["clay"]["r2"] - ss["PINN-GNN"]["clay"]["r2"]
ax.annotate(f"+{d_clay:.2f}", (xg[j] + w, ss["SemiSup-GNN"]["clay"]["r2"]),
            xytext=(0, 4), textcoords="offset points", ha="center", fontsize=5.8)
style.panel_letter(ax, "b", dx=-0.20)

# ── (c) physics pretraining: low-data learning curve ─────────────────────
ax = fig.add_subplot(gs[2])
sizes = ld["sizes"]
cold = [float(np.mean(ld["cold"][str(n)])) for n in sizes]
warm = [float(np.mean(ld["warm"][str(n)])) for n in sizes]
ax.axhline(0, color=style.GRID, lw=0.8)
ax.plot(sizes, cold, "-o", color=style.GREY_DARK, ms=3.5, lw=1.2, zorder=3)
ax.plot(sizes, warm, "--s", color=style.VERMILION, ms=3.5, lw=1.2, zorder=3)
ax.annotate("cold start", (sizes[-1], cold[-1]), xytext=(-2, 7),
            textcoords="offset points", ha="right", color=style.GREY_DARK,
            fontsize=6.5)
ax.annotate("physics-pretrained", (sizes[-2], warm[-2]), xytext=(4, -14),
            textcoords="offset points", ha="left", color=style.VERMILION,
            fontsize=6.5)
ax.set_xlabel(r"labelled training samples $n$")
ax.set_ylabel(r"mean $R^2$ over five targets")
ax.set_xticks(sizes)
ax.set_ylim(-0.15, 0.65)
style.panel_letter(ax, "c", dx=-0.30)

style.save(fig, "fig5_levers")
