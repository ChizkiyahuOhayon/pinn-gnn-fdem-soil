"""Build notebooks/quickstart.ipynb with its outputs, so the results are visible without running it.

    PYTHONPATH=. python scripts/make_notebook.py

The cells are executed in this process (no Jupyter needed); text output and
matplotlib figures are stored in the notebook as they would be after "Run all".
"""

import base64
import contextlib
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CELLS = [
    ("md", """# PINN-GNN quickstart

This notebook loads the two UGent fields, shows the physics model, trains PINN-GNN on one split of the
benchmark of Mendoza et al. (2025) and reloads the paper's results. Every output below was produced by running
the cells in order on a laptop CPU.

```bash
pip install -r requirements.txt          # in Colab: !pip install -r requirements.txt
python scripts/download_data.py          # data/ugent from Zenodo (already in the repository)
```"""),
    ("code", """import numpy as np, torch
from dataclasses import replace
from pinngnn.config import CFG, TARGET_COLS
from pinngnn.data import load_dataset
torch.set_num_threads(4)

ds = load_dataset("data/ugent")
Y = ds.scaler_tgt.inverse_transform(ds.df[TARGET_COLS].values)
for site in ("middelkerke", "proefhoeve"):
    m = ds.df.site.values == site
    print(f"{site:12s}", "  ".join(f"{t} {Y[m, i].mean():.3f}" for i, t in enumerate(TARGET_COLS)))"""),
    ("md", """## The physics model
A uniform 20 mS/m earth reads close to 20 mS/m on the 1 m and 2 m HCP coils of the DUALEM-21HS (the 0.5 m
coil reads lower because the sled lifts it 0.165 m above the ground); a conductive subsoil raises the deep coils
more than the shallow ones."""),
    ("code", """from pinngnn.physics import PhysicsLoss
fwd = PhysicsLoss().forwards[1]                                  # DUALEM-21HS (Proefhoeve)
for name, sigma in [("uniform 20 mS/m", [0.02, 0.02, 0.02]), ("conductive subsoil", [0.02, 0.06, 0.06])]:
    eca = fwd(torch.tensor([sigma], dtype=torch.float64)).numpy()[0]
    print(f"{name:20s}", "  ".join(f"{c.name} {v:5.1f}" for c, v in zip(fwd.coils, eca)), "mS/m")"""),
    ("md", """## Train PINN-GNN on one split of the benchmark
Split 0 of the protocol of Mendoza et al. (2025): 30 % of every field and depth layer is held out. A three-member
ensemble keeps this cell to about a minute; the paper uses ten members and 100 splits."""),
    ("code", """from pinngnn.benchmark import mendoza_splits, per_field_r2
from pinngnn.train import run_cv
tr, te = mendoza_splits(ds.df.site.values, ds.df.depth.values, n=1)[0]
res = run_cv(ds, replace(CFG, n_ensemble=3), use_gnn=True, folds=[(tr, te)], verbose=False)
for site, r2 in per_field_r2(Y[te], res["pred"][te], ds.df.site.values[te]).items():
    print(f"{site:12s}", "  ".join(f"{t} {v:+.2f}" for t, v in zip(TARGET_COLS, r2)), f"| mean {r2.mean():+.3f}")"""),
    ("md", """## The paper's benchmark, reloaded
Median per-field test $R^2$ over the 100 splits, from the result files in `experiments/cea_v1/mendoza`."""),
    ("code", """import sys; sys.path.insert(0, "figures")
from make_tables import mendoza_scores, exists, BASELINES
rows = []
for m in BASELINES + ["PINN-GNN"]:
    if exists("mendoza", m):
        s = mendoza_scores(m)
        rows.append((m, s["middelkerke"].mean(), s["proefhoeve"].mean()))
print(f"{'method':24s} Middelkerke  Proefhoeve")
for m, a, b in sorted(rows, key=lambda r: r[1] + r[2]):
    print(f"{m:24s} {a:+11.3f} {b:+11.3f}")"""),
    ("md", "## Maps of the five properties at 10 cm"),
    ("code", """import matplotlib.pyplot as plt, matplotlib.image as mpimg
plt.figure(figsize=(12, 7)); plt.imshow(mpimg.imread("assets/maps.png")); plt.axis("off"); plt.show()"""),
]


def run():
    ns, cells = {"__name__": "__main__"}, []
    for i, (kind, src) in enumerate(CELLS):
        if kind == "md":
            cells.append({"cell_type": "markdown", "metadata": {}, "source": src.splitlines(True)})
            continue
        buf, outputs = io.StringIO(), []
        plt.show = lambda *a, **k: None
        with contextlib.redirect_stdout(buf):
            exec(compile(src, f"<cell {i}>", "exec"), ns)
        if buf.getvalue():
            outputs.append({"output_type": "stream", "name": "stdout", "text": buf.getvalue().splitlines(True)})
        for num in plt.get_fignums():
            png = io.BytesIO()
            plt.figure(num).savefig(png, format="png", dpi=90, bbox_inches="tight")
            outputs.append({"output_type": "display_data", "metadata": {},
                            "data": {"image/png": base64.b64encode(png.getvalue()).decode(), "text/plain": ["<Figure>"]}})
        plt.close("all")
        cells.append({"cell_type": "code", "execution_count": len([c for c in cells if c["cell_type"] == "code"]) + 1,
                      "metadata": {}, "outputs": outputs, "source": src.splitlines(True)})
        print(f"cell {i} done", flush=True)
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    Path("notebooks").mkdir(exist_ok=True)
    Path("notebooks/quickstart.ipynb").write_text(json.dumps(nb, indent=1))
    print("wrote notebooks/quickstart.ipynb")


if __name__ == "__main__":
    run()
