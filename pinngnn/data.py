"""
data.py — load both DUALEM survey sites, spatially match EM to soil samples,
engineer physics-informed features, and expose everything the trainer needs.

Two sites (see CLAUDE.md / paper Sec. 3.2):

  Site 1  Middelkerke  DUALEM-421S  coils HCP1/PRP1/HCP2/PRP2/HCP4/PRP4
  Site 2  Proefhoeve   DUALEM-21HS  coils HCPH/PRPH/HCP1/PRP1/HCP2/PRP2

Each site: 15 cLHS locations x 2 depths (10 cm topsoil, 50 cm subsoil).
After KD-tree spatial matching and dropping incomplete rows -> N = 59 pairs.

The raw 12 EM channels are renamed to a common C1..C6 (QP) / C1..C6 (IP) frame.
Crucially the *generic* index is ordered so that:
    C1, C3, C5  are the HCP coils (shallow -> deep)
    C2, C4, C6  are the PRP coils (shallow -> deep)
which lets the physics module address coils by geometry uniformly across sites.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler

from .config import TARGET_COLS
from . import physics

# ── raw column names per instrument (site-specific order) ──────────────────
COIL_QP_421S = ["HCP1QP", "PRP1QP", "HCP2QP", "PRP2QP", "HCP4QP", "PRP4QP"]
COIL_IP_421S = ["HCP1IP", "PRP1IP", "HCP2IP", "PRP2IP", "HCP4IP", "PRP4IP"]
COIL_QP_21HS = ["HCPHQP", "PRPHQP", "HCP1QP", "PRP1QP", "HCP2QP", "PRP2QP"]
COIL_IP_21HS = ["HCPHIP", "PRPHIP", "HCP1IP", "PRP1IP", "HCP2IP", "PRP2IP"]

# Generic frame: index 0..5 -> C1..C6.  Both instruments are already stored
# shallow->deep with HCP,PRP interleaved, so the renaming below is a 1:1 map.
GENERIC_QP = [f"C{i+1}_QP" for i in range(6)]
GENERIC_IP = [f"C{i+1}_IP" for i in range(6)]

# Coil geometry (separation s in m, orientation) keyed by site, in C1..C6 order.
# PRP separations carry the conventional +0.1 m offset of DUALEM perpendicular
# coils. These are consumed by pinngnn.physics for the forward operator.
COIL_GEOM = {
    "middelkerke": [(1.0, "HCP"), (1.1, "PRP"), (2.0, "HCP"),
                    (2.1, "PRP"), (4.0, "HCP"), (4.1, "PRP")],
    "proefhoeve": [(0.5, "HCP"), (0.6, "PRP"), (1.0, "HCP"),
                   (1.1, "PRP"), (2.0, "HCP"), (2.1, "PRP")],
}
HCP_IDX = [0, 2, 4]  # C1, C3, C5 are HCP coils (shallow -> deep)


@dataclass
class Dataset:
    """Everything the trainer consumes, computed once."""
    df: pd.DataFrame                 # one row per matched soil-EM pair (N rows)
    feat_cols: List[str]            # 24 input feature columns (standardised)
    em_cols: List[str]              # 12 raw-EM columns (standardised) subset
    phys_cols: List[str]            # 8 physics feature columns subset
    aux_cols: List[str]             # 4 context columns subset
    scaler_tgt: StandardScaler      # to invert target standardisation
    # physics tensors (raw, pre-standardisation), in S/m and m:
    eca_obs: np.ndarray             # (N, 3) observed ECa from the 3 HCP coils
    coil_s: np.ndarray              # (N, 3) HCP coil separations
    coil_ori: List[str]             # ['HCP','HCP','HCP']
    xy: np.ndarray                  # (N, 2) Lambert-72 coordinates
    scaler_em: StandardScaler = None  # EM-channel scaler (to align unlabeled nodes)

    def copy_subset(self, mask: np.ndarray) -> "Dataset":
        """
        Return a new Dataset for the rows selected by boolean `mask`, with the
        target scaler refit *independently* on the subset (used by the
        site-only ablation variants A5/A6 — see paper Table 3 footnote).
        """
        mask = np.asarray(mask, dtype=bool)
        idx = np.where(mask)[0]
        sub = self.df[mask].reset_index(drop=True).copy()
        raw = self.scaler_tgt.inverse_transform(sub[TARGET_COLS].values)
        sc = StandardScaler().fit(raw)
        sub[TARGET_COLS] = sc.transform(raw)
        return Dataset(
            df=sub, feat_cols=self.feat_cols, em_cols=self.em_cols,
            phys_cols=self.phys_cols, aux_cols=self.aux_cols, scaler_tgt=sc,
            scaler_em=self.scaler_em,
            eca_obs=self.eca_obs[idx], coil_s=self.coil_s[idx],
            coil_ori=self.coil_ori, xy=self.xy[idx],
        )


def _load_site(em_csv, soil_csv, loc_csv, qp_cols, ip_cols, site, radius):
    em = pd.read_csv(em_csv)
    soil = pd.read_csv(soil_csv)
    locs = pd.read_csv(loc_csv)

    samp_xy = locs[["x", "y"]].values
    em_xy = em[["x", "y"]].values
    tree = cKDTree(em_xy)
    dists, idxs = tree.query(samp_xy, k=1)

    records = []
    for i, (dist, em_idx) in enumerate(zip(dists, idxs)):
        if dist > radius:
            continue
        em_row = em.iloc[em_idx]
        lx, ly = locs.iloc[i]["x"], locs.iloc[i]["y"]
        # all soil rows (both depths) within 1 m of this location
        d_soil = np.hypot(soil["x"] - lx, soil["y"] - ly)
        soil_rows = soil[d_soil < 1.0]
        if len(soil_rows) == 0:
            soil_rows = soil.iloc[[d_soil.values.argmin()]]
        for _, s in soil_rows.iterrows():
            rec = {c: em_row[c] for c in qp_cols + ip_cols}
            rec["x"], rec["y"], rec["em_dist"] = em_row["x"], em_row["y"], dist
            for t in TARGET_COLS + ["rperm"]:
                if t in s.index:
                    rec[t] = s[t]
            rec["depth"] = s.get("depth", np.nan)
            rec["temp"] = s.get("temp", 25.0)
            rec["site"] = site
            records.append(rec)
    df = pd.DataFrame(records)
    df = df.rename(columns=dict(zip(qp_cols + ip_cols, GENERIC_QP + GENERIC_IP)))
    return df


def load_dataset(data_dir: str = ".") -> Dataset:
    """Load, match, engineer features, standardise. Returns a Dataset."""
    df1 = _load_site(
        f"{data_dir}/middelkerke_421S_raw.csv",
        f"{data_dir}/middelkerke_soil_analysis.csv",
        f"{data_dir}/middelkerke_samp_locations.csv",
        COIL_QP_421S, COIL_IP_421S, "middelkerke", radius=5.0,
    )
    df2 = _load_site(
        f"{data_dir}/proefhoeve_21HS_raw.csv",
        f"{data_dir}/proefhoeve_soil_analysis.csv",
        f"{data_dir}/proefhoeve_samp_locations.csv",
        COIL_QP_21HS, COIL_IP_21HS, "proefhoeve", radius=3.0,
    )
    df = pd.concat([df1, df2], ignore_index=True)
    df = df.dropna(subset=GENERIC_QP + GENERIC_IP + TARGET_COLS).reset_index(drop=True)

    # ---- context features ----
    df["site_flag"] = (df["site"] == "middelkerke").astype(float)
    df["temp"] = df["temp"].fillna(25.0)
    df["temp_norm"] = (df["temp"] - 25.0) / 5.0
    df["depth_bin"] = (df["depth"].fillna(10) > 15).astype(float)
    df["depth_cont"] = df["depth"].fillna(10) / 50.0

    # ---- physics-informed engineered features (kept RAW here, scaled later) ----
    # Depth-sensitivity ratio (McNeill 1980): deepest / shallowest HCP coil.
    df["ratio_QP"] = df["C5_QP"] / (df["C1_QP"].abs() + 1e-6)
    df["ratio_IP"] = df["C5_IP"] / (df["C1_IP"].abs() + 1e-6)
    # Temperature-corrected QP (Sheets & Hendrickx 1995, simplified linear form).
    tc_factor = 1.0 / (1.0 + 0.02 * (df["temp"] - 25.0))
    for c in GENERIC_QP:
        df[c + "_tc"] = df[c] * tc_factor

    # ---- observed apparent conductivity for the physics loss (RAW, S/m) ----
    # ECa from each HCP coil via McNeill LIN on the *measured* QP (ppm).
    eca_obs = np.zeros((len(df), len(HCP_IDX)), dtype=np.float32)
    coil_s = np.zeros_like(eca_obs)
    for r in range(len(df)):
        geom = COIL_GEOM[df.loc[r, "site"]]
        for k, ci in enumerate(HCP_IDX):
            s = geom[ci][0]
            qp = df.loc[r, f"C{ci+1}_QP"]
            coil_s[r, k] = s
            eca_obs[r, k] = physics.lin_eca_np(qp, s)
    coil_ori = ["HCP"] * len(HCP_IDX)

    # ---- column groups ----
    em_cols = GENERIC_QP + GENERIC_IP                      # 12
    phys_cols = ["ratio_QP", "ratio_IP"] + [c + "_tc" for c in GENERIC_QP]  # 8
    aux_cols = ["depth_bin", "depth_cont", "site_flag", "temp_norm"]        # 4
    feat_cols = em_cols + phys_cols + aux_cols             # 24

    # ---- standardise features and targets ----
    scaler_em = StandardScaler().fit(df[em_cols])
    df[em_cols] = scaler_em.transform(df[em_cols])
    df[phys_cols] = StandardScaler().fit_transform(df[phys_cols])
    scaler_tgt = StandardScaler()
    df[TARGET_COLS] = scaler_tgt.fit_transform(df[TARGET_COLS])

    print(f"[data] loaded {len(df)} pairs  "
          f"(Site1={int((df['site']=='middelkerke').sum())}, "
          f"Site2={int((df['site']=='proefhoeve').sum())})")

    return Dataset(
        df=df, feat_cols=feat_cols, em_cols=em_cols, phys_cols=phys_cols,
        aux_cols=aux_cols, scaler_tgt=scaler_tgt, scaler_em=scaler_em,
        eca_obs=eca_obs, coil_s=coil_s, coil_ori=coil_ori,
        xy=df[["x", "y"]].values.astype(np.float64),
    )
