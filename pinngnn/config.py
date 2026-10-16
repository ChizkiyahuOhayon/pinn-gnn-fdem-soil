"""
config.py — central configuration: paths, device, hyper-parameters.

A single CFG object is imported everywhere so the whole pipeline is driven from
one place; experiments derive variants with dataclasses.replace. The defaults
are the configuration of the paper. Config.quick() is a smoke-test preset.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace

import torch


# ──────────────────────────────────────────────────────────────────────────
# Device
# ──────────────────────────────────────────────────────────────────────────
def pick_device(prefer: str = "cpu") -> torch.device:
    """
    Choose a torch device.

    NOTE: the differentiable physics core uses *complex* tensors (torch.cfloat),
    several ops of which are not implemented on Apple's MPS backend as of
    torch 2.8. We therefore default to CPU — for the tiny models used here
    (24-dim input, <60 samples) CPU is also faster than MPS due to kernel
    launch overhead. Pass prefer="mps"/"cuda" to override (physics forward will
    transparently fall back to CPU if an op is unsupported).
    """
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ──────────────────────────────────────────────────────────────────────────
# Target soil properties
# ──────────────────────────────────────────────────────────────────────────
TARGET_COLS = ["vwc", "CEC", "clay", "bd", "ecw"]
TARGET_UNITS = {
    "vwc": "m3/m3",
    "CEC": "cmol/kg",
    "clay": "%",
    "bd": "g/cm3",
    "ecw": "S/m",
}
# Index of each target inside a 5-vector — used by the physics module.
T_VWC, T_CEC, T_CLAY, T_BD, T_ECW = 0, 1, 2, 3, 4


@dataclass
class Config:
    # ---- paths ----
    data_dir: str = "data/ugent"
    out_dir: str = "results"

    # ---- device / repro ----
    device_pref: str = "cpu"
    seed: int = 0

    # ---- feature dims ----
    input_dim: int = 24          # 12 raw EM + 8 physics + 4 context
    n_targets: int = 5

    # ---- model ----
    hidden: int = 192
    dropout: float = 0.2
    gnn_hidden: int = 64
    gnn_k: int = 5
    gnn_max_dist: float = 200.0  # metres

    # ---- optimisation ----
    lr: float = 1e-3
    weight_decay: float = 1e-3
    epochs: int = 500
    patience: int = 150
    grad_clip: float = 1.0
    eta_min_ratio: float = 0.01  # cosine annealing floor = lr * this

    # ---- loss ----
    target_weights: tuple = (1.5, 1.0, 1.2, 1.0, 1.5)
    lambda_phys: float = 0.2
    physics_mode: str = "layered"  # "layered" | "homogeneous" | "off"
    learn_calibration: bool = True # learn basement EC and per-coil gains
    n_colloc: int = 128            # unlabelled soundings per field per ensemble member

    # ---- target normalisation ----
    # "stratum": standardise within field x depth (default), "site", or "pooled".
    target_norm: str = "stratum"

    # ---- checkpoint selection ----
    # Each ensemble member holds out val_frac of its training cores and keeps
    # the weights with the lowest validation data loss: with a few dozen cores
    # the training-loss minimum is the most over-fitted point.
    val_frac: float = 0.12

    # ---- ensemble / CV ----
    n_ensemble: int = 10

    def device(self) -> torch.device:
        return pick_device(self.device_pref)

    def quick(self) -> "Config":
        """A fast preset for smoke-testing the full pipeline end-to-end."""
        return replace(self, epochs=300, patience=60, n_ensemble=3)


CFG = Config(data_dir=os.environ.get("PINNGNN_DATA", "data/ugent"))
