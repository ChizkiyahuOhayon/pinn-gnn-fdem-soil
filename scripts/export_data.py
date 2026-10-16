"""Build the data package that the README links to (raw UGent files + matched core table).

    PYTHONPATH=. .venv/bin/python scripts/export_data.py --out release/pinn-gnn-ugent-data

The raw files are the open dataset of Mendoza Veirana (2024), Zenodo
10.5281/zenodo.13465721, CC BY 4.0, copied unchanged. `cores_matched.csv` is the
table every experiment starts from: one row per soil core with its field, depth,
coordinates, the 12 channels of the nearest sounding and the five targets
(EC_w from the HydraProbe permittivities, Logsdon et al. 2010 + Hilhorst 2000).
"""

import argparse
import shutil
import zipfile
from pathlib import Path

from pinngnn.config import CFG, TARGET_COLS
from pinngnn.data import GENERIC_IP, GENERIC_QP, load_dataset

README = """PINN-GNN data package
=====================

raw/   The open UGent dataset of Mendoza Veirana (2024), copied unchanged.
       G. Mendoza Veirana, "Data set. Quantitative soil characterization using
       frequency domain electromagnetic induction method in heterogeneous fields",
       Zenodo, doi:10.5281/zenodo.13465721, licence CC BY 4.0.
       Described in Mendoza Veirana et al. (2025), Hydrol. Earth Syst. Sci. 29, 2837-2850.

cores_matched.csv
       The 60 soil cores (15 locations x 2 depths x 2 fields) matched to their
       nearest DUALEM sounding, as used in the paper.
       site            middelkerke (DUALEM-421S) | proefhoeve (DUALEM-21HS)
       depth_cm        10 | 50
       x, y            Belgian Lambert 72 (m)
       sounding_dist_m distance from the core to the matched sounding (m)
       C1_QP..C6_QP    quadrature channels, LIN EC_a in mS/m; C1,C3,C5 = HCP
                       shallow->deep, C2,C4,C6 = PRP shallow->deep
       C1_IP..C6_IP    in-phase channels (ppt)
       temp_C          probe temperature at sampling
       vwc             volumetric water content (m3/m3)
       CEC             cation-exchange capacity (cmol_c/kg)
       clay            clay content (%)
       bd              bulk density (g/cm3)
       ecw             pore-water EC (S/m) from the HydraProbe permittivities
                       (Logsdon et al. 2010 bulk EC at 50 MHz, Hilhorst 2000)

Licence: CC BY 4.0 (inherited). Please cite the dataset above and the paper.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="release/pinn-gnn-ugent-data")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(CFG.data_dir).glob("*.csv")):
        shutil.copy2(f, out / "raw" / f.name)

    ds = load_dataset(CFG.data_dir)
    df = ds.df.copy()
    df[ds.em_cols] = ds.scaler_em.inverse_transform(df[ds.em_cols])
    df[TARGET_COLS] = ds.scaler_tgt.inverse_transform(df[TARGET_COLS])
    table = df[["site", "depth", "x", "y", "em_dist", *GENERIC_QP, *GENERIC_IP, "temp", *TARGET_COLS]]
    table = table.rename(columns={"depth": "depth_cm", "em_dist": "sounding_dist_m", "temp": "temp_C"})
    table.round(6).to_csv(out / "cores_matched.csv", index=False)
    (out / "README.txt").write_text(README)

    archive = out.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob("*")):
            if f.is_file():
                z.write(f, Path(out.name) / f.relative_to(out))
    print(f"wrote {out}/ ({len(table)} cores) and {archive} ({archive.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
