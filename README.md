<p align="center">
  <img src="assets/architecture.png" alt="PINN-GNN architecture" width="880px">
</p>

<h2 align="center">Multi-property soil mapping from electromagnetic induction surveys<br>with physics-informed graph neural networks</h2>

<p align="center">
  <b>Zhao Liu</b><sup>1</sup>, <b>William Kenny</b><sup>2</sup>, <b>Gary Gillespie</b><sup>2</sup>, <b>Declan T. Delaney</b><sup>1</sup><br>
  <sup>1</sup>School of Electrical and Electronic Engineering, <sup>2</sup>School of Agriculture and Food Science, University College Dublin
</p>

<p align="center">
  <a href="#-results"><img src="https://img.shields.io/badge/Benchmark-Mendoza%20et%20al.%202025-2E6F9E?style=for-the-badge"></a>
  <a href="https://doi.org/10.5281/zenodo.13465721"><img src="https://img.shields.io/badge/Data-Zenodo-1682D4?style=for-the-badge&logo=zenodo&logoColor=white"></a>
  <a href="notebooks/quickstart.ipynb"><img src="https://img.shields.io/badge/Quickstart-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white"></a>
  <img src="https://img.shields.io/badge/License-MIT-555555?style=for-the-badge">
</p>

## 📜 News
- **[2026/10]** Code, processed data, all result files and the scripts that rebuild every table and figure of the paper are released.

## ✒️ Contents
- [Overview](#-overview)
- [Installation](#-installation)
- [Data](#-data)
- [Reproduce the paper](#-reproduce-the-paper)
- [Results](#-results)
- [Use PINN-GNN on your own survey](#%EF%B8%8F-use-pinn-gnn-on-your-own-survey)
- [Repository layout](#%EF%B8%8F-repository-layout)
- [Citation](#-citation)
- [Acknowledgements](#-acknowledgements)

## 👀 Overview
A frequency-domain electromagnetic induction (FDEM) survey records tens of thousands of multi-coil readings per
field, while laboratory analyses exist for a few dozen soil cores. **PINN-GNN** predicts five soil properties jointly,
water content θ, cation-exchange capacity (CEC), clay, bulk density ρ<sub>b</sub> and pore-water conductivity
EC<sub>w</sub>, and learns from both parts of the data:

- a **data loss** on the labelled cores, through a local MLP and a graph network (GCN) over neighbouring cores;
- a **physics loss** on *unlabelled* soundings: the network predicts the topsoil and subsoil state, the pedophysical
  model of Fu et al. (2021) converts it to bulk conductivity, and a differentiable **layered-earth model of the
  DUALEM** predicts what each of its six coils should read, which is compared with what it recorded.

The forward model in `pinngnn/forward.py` is a batched PyTorch port of the Pair1D solver of Hanssens et al. (2019);
it agrees with the reference to round-off on every coil of the DUALEM-21S, -21HS and -421S and is differentiable
with respect to the layer conductivities.

## 🔧 Installation
```bash
git clone https://github.com/ChizkiyahuOhayon/pinn-gnn-fdem-soil.git
cd pinn-gnn-fdem-soil
python -m venv .venv && source .venv/bin/activate      # Python 3.9-3.12
pip install -r requirements.txt
pytest -q                                              # a few seconds on a laptop
```
Everything runs on a CPU. One split of the benchmark takes a few seconds, the full benchmark of PINN-GNN about an
hour on a laptop. The forward-model tests compare with the reference solver of Hanssens et al. and run when the
`FDEM` package of [orbit-ugent/FDEM_quantitative_soil](https://github.com/orbit-ugent/FDEM_quantitative_soil)
is on the Python path; otherwise they are skipped.

## 📦 Data
The study uses the open dataset of Mendoza Veirana (2024): two Belgian fields surveyed with DUALEM instruments and
analysed at 15 locations and two depths each (licence CC BY 4.0). The raw files are in `data/ugent/` and can be
fetched again from Zenodo:
```bash
python scripts/download_data.py            # -> data/ugent/, doi:10.5281/zenodo.13465721
```
`data/cores_matched.csv` is the table every experiment starts from: the 60 cores, the 12 channels of the nearest
sounding and the five targets. `python scripts/export_data.py` packs the raw files and this table into one
archive (`release/pinn-gnn-ugent-data.zip`).

| Field | Instrument (coil separations) | Soundings | Cores | Setting |
|---|---|---:|---:|---|
| Middelkerke | DUALEM-421S (1, 2, 4 m) | 30,154 | 30 | saline coastal polder |
| Proefhoeve | DUALEM-21HS (0.5, 1, 2 m) | 27,374 | 30 | freshwater inland farm |

## 🚀 Reproduce the paper
Every number in the paper comes from one of the commands below. Results go to `experiments/cea_v1/`, and finished
entries are skipped on a rerun. The result files of the paper are already in the repository, so step 5 rebuilds all
tables and figures without training anything.

```bash
export PYTHONPATH=.
# 1. benchmark of Mendoza et al. (100 splits), leave-one-out and spatial blocks: 11 baselines + PINN-GNN
python scripts/run_benchmark.py --protocol mendoza
python scripts/run_benchmark.py --protocol loo
python scripts/run_benchmark.py --protocol block
# 2. ablations and the physics weight
python scripts/run_benchmark.py --protocol mendoza --methods "w/o physics loss" "w/o GCN" "pooled normalisation" "raw EM inputs"
python scripts/run_benchmark.py --protocol block --methods "w/o physics loss" "homogeneous earth" "w/o calibration" \
                                "w/o GCN" "pooled normalisation" "raw EM inputs"
for lam in 0.05 0.1 0.4; do python scripts/run_benchmark.py --protocol mendoza --methods PINN-GNN --lam $lam --tag _lam$lam; done
# 3. fewer calibration cores; transfer to the other field
python scripts/run_learning_curve.py
python scripts/run_transfer.py
# 4. maps of both fields
python scripts/run_fullfield.py
python scripts/run_fullfield_baselines.py
# 5. tables and figures (minutes, no training)
bash scripts/make_figures.sh
```
`notebooks/quickstart.ipynb` walks through loading the data, the physics model, one benchmark split and the saved
results, with its outputs included.

## 📊 Results
**Benchmark of Mendoza et al. (2025)**: median test R² over the same 100 random splits per field, all methods trained
on the same cores with the same inputs and every choice made on the training cores. The published LS2 values were
selected on the test splits and are listed for reference.

| Method | Middelkerke θ | CEC | Clay | ρ<sub>b</sub> | EC<sub>w</sub> | **Mean** | Proefhoeve θ | CEC | Clay | ρ<sub>b</sub> | EC<sub>w</sub> | **Mean** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *LS2, published* | *0.19* | *0.17* | *−0.01* | *0.08* | *0.41* | *0.17* | *0.31* | *0.54* | *0.52* | *0.42* | *0.64* | *0.49* |
| LS2 (Mendoza et al.) | −0.26 | −0.40 | −0.48 | −0.10 | 0.13 | −0.22 | 0.21 | 0.32 | 0.29 | 0.10 | 0.46 | 0.28 |
| Random forest | 0.42 | −0.05 | −0.16 | −0.05 | 0.13 | 0.06 | 0.04 | 0.51 | 0.49 | 0.35 | 0.48 | 0.37 |
| RF regression kriging | 0.40 | −0.37 | −0.49 | −0.22 | 0.03 | −0.13 | 0.10 | 0.48 | 0.55 | 0.36 | 0.49 | 0.40 |
| Gaussian process | −0.05 | −0.43 | −0.39 | −0.27 | 0.12 | −0.20 | 0.07 | 0.77 | 0.69 | 0.22 | 0.53 | 0.46 |
| TabPFN | 0.51 | −0.06 | −0.09 | −0.08 | 0.22 | 0.10 | 0.16 | 0.68 | 0.67 | 0.09 | 0.54 | 0.43 |
| TabPFN-KpR | 0.32 | −0.04 | −0.15 | −0.28 | 0.02 | −0.03 | −0.01 | 0.57 | 0.28 | 0.00 | 0.38 | 0.24 |
| **PINN-GNN (ours)** | **0.51** | **0.12** | −0.09 | 0.00 | **0.28** | **0.17** | **0.29** | 0.68 | 0.72 | 0.21 | 0.52 | **0.48** |

Ridge, PLSR, SVR, MLP and CatBoost are in `tables/main.tex`. Under leave-one-out over all 60 cores PINN-GNN reaches a
mean R² of **0.63** (Gaussian process 0.61, TabPFN 0.59); where whole parts of a field have no calibration core, the
physics loss adds 0.07.

<p align="center"><img src="assets/benchmark.png" width="880px"></p>

**Maps.** The calibrated ensemble applied to every sounding, at 10 cm (one colour scale per panel):
<p align="center"><img src="assets/maps.png" width="880px"></p>

Clay from the same 60 cores, PINN-GNN against three baselines:
<p align="center"><img src="assets/compare.png" width="720px"></p>

## 🗺️ Use PINN-GNN on your own survey
```python
from pinngnn.config import CFG
from pinngnn.data import load_dataset, survey_features
from pinngnn.train import fit_ensemble, predict

ds = load_dataset("data/ugent")                          # cores matched to their nearest sounding
model = fit_ensemble(ds, CFG)                            # ten-member ensemble, data + physics loss
X, xy, eca = survey_features(ds, "proefhoeve", depth_cm=10)
maps = predict(model, X, xy, ["proefhoeve10"] * len(X))  # (members, soundings, 5), physical units
```
For another DUALEM survey, add the field to `SURVEYS` in `pinngnn/data.py` and to `SITE_INSTRUMENT` in
`pinngnn/physics.py`; another loop-loop instrument only needs its coil list in `pinngnn/forward.py`.

## 🗂️ Repository layout
```
pinngnn/             the method
  forward.py         differentiable layered-earth FDEM forward model (port of Pair1D)
  physics.py         Fu et al. (2021) mixing model and the physics-consistency loss
  models.py          local MLP, GCN and the inductive graph operator
  train.py           cross-validation trainer, deep ensemble, map inference
  data.py            loading, core-to-sounding matching, input features, EC_w
  benchmark.py       evaluation protocols and the eleven baselines
  geostat.py         variogram fitting and kriging (RF-RK, TabPFN-KpR)
scripts/             experiment entry points (run_*.py), data and notebook tools
figures/             scripts that rebuild every figure and table of the paper
tables/              LaTeX tables written by figures/make_tables.py
experiments/cea_v1/  result files of the paper
data/                UGent data and the matched core table
notebooks/           quickstart notebook with outputs
tests/               unit tests
```

## 📝 Citation
```bibtex
@article{liu2026pinngnn,
  title   = {Multi-property soil mapping from electromagnetic induction surveys with physics-informed graph neural networks},
  author  = {Liu, Zhao and Kenny, William and Gillespie, Gary and Delaney, Declan T.},
  journal = {Computers and Electronics in Agriculture},
  note    = {under review},
  year    = {2026}
}
```
Please also cite the dataset: G. Mendoza Veirana, *Data set. Quantitative soil characterization using frequency
domain electromagnetic induction method in heterogeneous fields*, Zenodo, 2024, doi:10.5281/zenodo.13465721.

## 🙏 Acknowledgements
This work is part of the Green ERA-HUB AGROSOIL project, funded by the Department of Agriculture, Food and the Marine
(DAFM), Ireland, under grant Green ERAHUB-2024GEH454. We thank G. Mendoza Veirana and co-authors and the Ghent
University field teams for the open dataset, and D. Hanssens for the FDEM reference solver.
