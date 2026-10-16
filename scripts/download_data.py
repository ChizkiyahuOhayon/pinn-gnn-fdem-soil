"""Download the open UGent dataset (Mendoza Veirana, 2024) from Zenodo into data/ugent.

    python scripts/download_data.py

Record 10.5281/zenodo.13465721, CC BY 4.0: the two DUALEM surveys, the soil
analyses and the sampling locations of Middelkerke and Proefhoeve. Files that are
already present with the right size are skipped.
"""

import argparse
import json
import urllib.request
from pathlib import Path

RECORD = "https://zenodo.org/api/records/13465721"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="data/ugent")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(RECORD) as r:
        files = json.load(r)["files"]
    for f in files:
        path = out / f["key"]
        if path.exists() and path.stat().st_size == f["size"]:
            print(f"ok    {f['key']}")
            continue
        urllib.request.urlretrieve(f["links"]["self"], path)
        print(f"got   {f['key']} ({f['size'] / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
