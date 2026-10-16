"""Build the LaTeX result tables of the CEA_v1 manuscript from experiments/cea_v1.

    PYTHONPATH=. .venv/bin/python CEA_v1/figures/make_tables.py

Writes ../tables/{main,loo_block,ablation,transfer}.tex next to this folder. Bold marks the
best and underline the second best entry of every column among the methods
evaluated here; the published values of Mendoza et al. (2025) are listed for
reference and not ranked, because their channel and degree were chosen on the
test splits.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402

sys.path.insert(0, str(style.ROOT))
from pinngnn.config import CFG, TARGET_COLS  # noqa: E402
from pinngnn.data import load_dataset  # noqa: E402

TAB = Path(__file__).resolve().parent.parent / "tables"
FIELDS = ("middelkerke", "proefhoeve")
# Mendoza et al. (2025), Fig. 6, LS2 row: median test R2 over 100 splits.
PUBLISHED = {"middelkerke": [0.19, 0.17, -0.01, 0.08, 0.41], "proefhoeve": [0.31, 0.54, 0.52, 0.42, 0.64]}
BASELINES = ["LS2 (Mendoza et al.)", "Ridge", "PLSR", "SVR", "GPR", "MLP", "RF", "CatBoost", "RF-RK",
             "TabPFN", "TabPFN-KpR"]
DISPLAY = {"LS2 (Mendoza et al.)": "LS2~\\citep{mendoza2025}", "RF": "Random forest",
           "RF-RK": "RF regression kriging", "TabPFN": "TabPFN~\\citep{hollmann2025}",
           "TabPFN-KpR": "TabPFN-KpR~\\citep{schmidinger2026kpr}", "GPR": "Gaussian process",
           "CatBoost": "CatBoost~\\citep{prokhorenkova2018}"}
ABLATIONS = ["PINN-GNN", "w/o physics loss", "homogeneous earth", "w/o calibration", "w/o GCN",
             "pooled normalisation", "raw EM inputs"]

ds = load_dataset(str(style.ROOT / CFG.data_dir))
Y = ds.scaler_tgt.inverse_transform(ds.df[TARGET_COLS].values)
SITE = ds.df["site"].values


def exists(protocol, m):
    return (style.EXP / protocol / f"{m.replace(' ', '_').replace('/', '-')}.npz").exists()


def mendoza_scores(m):
    """{field: (5,) median per-field R2} for method m under the Mendoza protocol."""
    preds, tests = style.load_split_preds("mendoza", m)
    out = {}
    for f in FIELDS:
        r = [[r2_score(Y[te][SITE[te] == f, k], p[SITE[te] == f, k]) for k in range(5)]
             for p, te in zip(preds, tests)]
        out[f] = np.median(r, 0)
    return out


def pooled_scores(protocol, m):
    preds, tests = style.load_split_preds(protocol, m)
    P = np.full_like(Y, np.nan)
    for p, te in zip(preds, tests):
        P[te] = p
    return np.array([r2_score(Y[:, k], P[:, k]) for k in range(5)])


def fmt(v, rank):
    s = f"{v:.2f}".replace("-0.00", "0.00").replace("-", "$-$")
    return f"\\textbf{{{s}}}" if rank == 0 else f"\\underline{{{s}}}" if rank == 1 else s


def ranked(rows):
    """rows: {name: array}; returns {name: [formatted cells]} with column-wise ranks."""
    names = list(rows)
    M = np.array([rows[n] for n in names])
    order = np.argsort(-M, 0)
    ranks = np.empty_like(order)
    for j in range(M.shape[1]):
        ranks[order[:, j], j] = np.arange(len(names))
    return {n: [fmt(v, r) for v, r in zip(M[i], ranks[i])] for i, n in enumerate(names)}


def main_table():
    methods = [m for m in BASELINES if exists("mendoza", m)] + ["PINN-GNN"]
    rows = {}
    for m in methods:
        s = mendoza_scores(m)
        rows[m] = np.concatenate([np.r_[s[f], s[f].mean()] for f in FIELDS])
    cells = ranked(rows)
    pub = np.concatenate([np.r_[PUBLISHED[f], np.mean(PUBLISHED[f])] for f in FIELDS])
    head = " & ".join([style.SHORT[t].replace("$", "$") for t in TARGET_COLS] + ["Mean"])
    lines = [r"\begin{tabular}{l" + "r" * 12 + "}", r"\toprule",
             r" & \multicolumn{6}{c}{Middelkerke (saline)} & \multicolumn{6}{c}{Proefhoeve (freshwater)} \\",
             r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}",
             f"Method & {head} & {head} \\\\", r"\midrule",
             r"\textcolor{gray}{LS2, published$^\dagger$} & "
             + " & ".join(f"\\textcolor{{gray}}{{{v:.2f}}}".replace("-", "$-$") for v in pub) + r" \\",
             r"\midrule"]
    for m in methods:
        name = DISPLAY.get(m, m) if m != "PINN-GNN" else r"\textbf{PINN-GNN (ours)}"
        row = (r"\rowcolor{rowours}" if m == "PINN-GNN" else "") + f"{name} & " + " & ".join(cells[m]) + r" \\"
        lines.append(row)
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines), rows


def loo_block_table():
    methods = [m for m in BASELINES if exists("loo", m) and exists("block", m)] + ["PINN-GNN"]
    methods = [m for m in methods if exists("loo", m) and exists("block", m)]
    rows = {m: np.r_[pooled_scores("loo", m), pooled_scores("loo", m).mean(),
                     pooled_scores("block", m).mean()] for m in methods}
    cells = ranked(rows)
    head = " & ".join([style.SHORT[t] for t in TARGET_COLS] + ["Mean", "Block"])
    lines = [r"\begin{tabular}{l" + "r" * 7 + "}", r"\toprule", f"Method & {head} \\\\", r"\midrule"]
    for m in methods:
        name = DISPLAY.get(m, m) if m != "PINN-GNN" else r"\textbf{PINN-GNN (ours)}"
        lines.append((r"\rowcolor{rowours}" if m == "PINN-GNN" else "") + f"{name} & " + " & ".join(cells[m]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def ablation_table():
    """Mendoza-protocol mean per field and spatial-block mean, with the change from the full model."""
    methods = [m for m in ABLATIONS if exists("mendoza", m) or exists("block", m)]
    lines = [r"\begin{tabular}{lrrr}", r"\toprule",
             r" & \multicolumn{2}{c}{Random splits} & Spatial \\",
             r"\cmidrule(lr){2-3}",
             r"Variant & Middelkerke & Proefhoeve & blocks \\", r"\midrule"]
    def vals(m):
        s = mendoza_scores(m) if exists("mendoza", m) else None
        b = pooled_scores("block", m).mean() if exists("block", m) else np.nan
        return np.array([s[f].mean() if s else np.nan for f in FIELDS] + [b])
    full = vals("PINN-GNN")
    for m in methods:
        v = vals(m)
        if m == "PINN-GNN":
            lines.append(r"\rowcolor{rowours}Full PINN-GNN & " + " & ".join(f"\\textbf{{{x:.3f}}}" for x in v) + r" \\")
            lines.append(r"\midrule")
            continue
        cells = []
        for x, y in zip(v, full):
            if np.isnan(x):
                cells.append("--")
            else:
                d = x - y
                cells.append(f"{x:.3f} \\textcolor{{gray}}{{\\scriptsize({d:+.3f})}}".replace("-", "$-$"))
        lines.append(f"{m} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def transfer_table():
    f = style.EXP / "transfer.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    ks = sorted(df.k.unique())
    lines = [r"\begin{tabular}{l" + "r" * (2 * len(ks)) + "}", r"\toprule",
             r" & \multicolumn{%d}{c}{Middelkerke $\rightarrow$ Proefhoeve} & \multicolumn{%d}{c}{Proefhoeve $\rightarrow$ Middelkerke} \\"
             % (len(ks), len(ks)),
             r"\cmidrule(lr){2-%d}\cmidrule(lr){%d-%d}" % (1 + len(ks), 2 + len(ks), 1 + 2 * len(ks)),
             "Method & " + " & ".join([f"$k={2 * k}$" for k in ks] * 2) + r" \\", r"\midrule"]
    rows = {}
    for m in df.method.unique():
        rows[m] = np.array([df[(df.method == m) & (df.source == s) & (df.k == k)]["mean"].values[0]
                            for s in FIELDS for k in ks])
    cells = ranked(rows)
    for m in rows:
        name = DISPLAY.get(m, m) if m != "PINN-GNN" else r"\textbf{PINN-GNN (ours)}"
        lines.append((r"\rowcolor{rowours}" if m == "PINN-GNN" else "") + f"{name} & " + " & ".join(cells[m]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


if __name__ == "__main__":
    TAB.mkdir(exist_ok=True)
    t, rows = main_table()
    (TAB / "main.tex").write_text(t)
    for name, fn in (("loo_block", loo_block_table), ("ablation", ablation_table), ("transfer", transfer_table)):
        try:
            out = fn()
        except Exception as e:  # a protocol may not have run yet
            print(f"[skip] {name}: {e}")
            continue
        if out:
            (TAB / f"{name}.tex").write_text(out)
    print("tables written to", TAB)
    for m, v in rows.items():
        print(f"{m:24s} M {v[5]:+.3f}  P {v[11]:+.3f}")
