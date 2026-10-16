#!/usr/bin/env bash
# Rebuild every table and figure of the paper from experiments/cea_v1 (no training).
#   bash scripts/make_figures.sh            # run from the repository root
set -euo pipefail
FIG=${FIG:-figures}
export PYTHONPATH=.
python "$FIG/make_tables.py"
python "$FIG/make_fig_sites.py"
python "$FIG/make_fig_benchmark.py"
python "$FIG/make_fig_scatter.py"
python "$FIG/make_fig_curves.py"
python "$FIG/make_fig_maps.py"
