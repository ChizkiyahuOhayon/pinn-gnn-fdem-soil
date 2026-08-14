# PINN-GNN for multi-property soil mapping from FDEM

**Physics-informed graph learning that predicts five soil properties at once from a single frequency-domain electromagnetic induction (FDEM) survey.**

This repository reproduces every result and figure in the manuscript *"Physics-informed
graph learning for simultaneous multi-property soil mapping from frequency-domain
electromagnetic induction data"* (target journal: *Computers and Electronics in
Agriculture*). It works on the open two-field Belgian DUALEM benchmark of
[Mendoza Veirana et al. (2025, HESS)](https://doi.org/10.5194/hess-29-2837-2025),
whose authors reported that quantitative soil mapping from FDEM there was *"far
from being accurate and methodologically solved."* We close much of that gap.

<p align="center"><img src="paper/figures/fig_teaser.pdf" width="90%"></p>

## What it does

From one multi-coil FDEM survey the model jointly predicts **water content θ,
cation-exchange capacity CEC, clay %, bulk density ρ_b, and imaginary
permittivity ε″**. It fuses:

1. a **local MLP** over 24 physics-informed features per sounding,
2. a **spatial graph-convolutional network** over a k-NN graph of sample locations, and
3. a **fully differentiable electromagnetic physics stack** (Fu-2021 mixing → Wait-1982
   Maxwell 1-D forward → McNeill LIN) that constrains predictions against the *measured*
   apparent conductivity in log-conductivity space.

## Headline results (leave-one-out CV, N = 59)

| target | Mean baseline | Poly-LS2 (prior best) | **PINN-GNN** |
|--------|:---:|:---:|:---:|
| θ | −0.03 | 0.33 | **0.45** |
| CEC | −0.03 | 0.84 | **0.87** |
| clay | −0.03 | 0.33 | **0.61** |
| ρ_b | −0.03 | 0.36 | **0.57** |
| ε″ | −0.03 | 0.42 | **0.53** |
| **mean** | −0.03 | 0.46 | **0.60** |

- **Mean R² 0.60** (95% bootstrap CI [0.39, 0.77]); improvement over the prior best
  **+0.15 [0.05, 0.28]**, P(Δ>0)=1.00. Best on all five targets against 12 baselines.
- Holds at **pedometric sample size** (n=59) — no large calibration required.
- **Robust**: mean R² 0.48 under leave-one-spatial-block-out CV; strong already at ~35 cores.
- **Honest attribution**: the dominant lever is validation-based checkpoint selection
  (0.49→0.61); the physics loss is a dose-dependent *transfer* regulariser.
- **Wall-to-wall maps** of all five properties across 57,528 soundings, with uncertainty.

## Repository layout

```
pinngnn/            core package (config, data, differentiable physics, models, training, baselines)
scripts/            experiment entry points (run_*.py)
data/ugent/         open Belgian FDEM + soil data (attribution in data/ugent/README.md)
experiments/        precomputed result files (so figures reproduce instantly)
paper/              manuscript (main.tex), references, and all figure scripts
```

## Install

```bash
git clone https://github.com/<your-user>/pinn-gnn-fdem-soil.git
cd pinn-gnn-fdem-soil
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.9+; CPU only (recommended — the complex-valued physics forward is
unsupported on Apple MPS, and the models are small enough that CPU is fastest).

## Reproduce in one line

The headline benchmark (Table 1/2, and the accuracy figures):

```bash
PYTHONPATH=. python scripts/run_v4_e1_belgium.py
```

Every figure regenerates from the precomputed `experiments/` files without any
retraining:

```bash
cd paper/figures && for f in make_*.py; do PYTHONPATH=. python "$f"; done
```

## Reproduce a specific result

| result | command | figure / table |
|--------|---------|----------------|
| LOO benchmark, 12 baselines + PINN/PINN-GNN | `python scripts/run_v4_e1_belgium.py` | Table 1–2, Fig 4–5 |
| Wall-to-wall property maps (all 57,528 soundings) | `python scripts/run_v5_fullfield.py` | Fig 6 |
| Robustness (spatial CV, learning curve, importance) | `python scripts/run_v5_rigor.py` | Fig 8 |
| Bootstrap CIs + uncertainty calibration | `python scripts/run_v5_ci.py` | Fig 9 |
| Honest hyperparameter search | `python scripts/run_v5_search.py` | (text) |
| Cross-site transfer + physics dose (LOSO) | `python scripts/run_v4_e2_loso_baselines.py`, `run_loso_reps.py`, `run_physics_study.py` | Table 3, Fig 7 |
| Ablation / semi-supervised / pretraining | `run_ablation.py`, `run_semisup.py`, `run_pretrain.py`, `run_lowdata.py` | Table 4, Fig 10 |

(Prefix every command with `PYTHONPATH=.` and run from the repo root.)

## Build the paper

```bash
cd paper && tectonic -X compile main.tex   # -> main.pdf (14 pp, two-column)
```

## Method in one paragraph

Each sounding's 12 raw EM channels (6 quadrature + 6 in-phase) are augmented with
McNeill depth-sensitivity ratios, temperature-corrected quadrature channels, and
site/depth context (24 features). A four-layer MLP and a two-layer GCN over a k-NN
graph of the sampling coordinates are concatenated into a linear head predicting the
five targets. Cross-validation is strictly **inductive and leakage-free**: the graph is
built on training nodes only, and a held-out node is attached to its nearest *training*
neighbours at inference (its label never enters the graph). During training a
differentiable physics-consistency loss maps predictions back to apparent conductivity
and penalises deviation from the measurement; checkpoints are chosen on an inner
validation split. See `paper/main.tex` for the full description.

## Data

The Belgian data under `data/ugent/` is redistributed unmodified from
[Mendoza Veirana et al. (2025)](https://github.com/orbit-ugent/FDEM_quantitative_soil)
under its original open licence — please cite them if you use it
(`data/ugent/README.md`).

## Citation

```bibtex
@article{liu2026pinngnn,
  title   = {Physics-informed graph learning for simultaneous multi-property soil
             mapping from frequency-domain electromagnetic induction data},
  author  = {Liu, Zhao and Delaney, Declan T.},
  journal = {Computers and Electronics in Agriculture (under review)},
  year    = {2026}
}
```

## License

Code: MIT (see `LICENSE`). Data: original licence of Mendoza Veirana et al. (2025).
