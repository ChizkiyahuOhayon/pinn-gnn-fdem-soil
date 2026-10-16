"""
pinngnn — physics-informed graph neural network for multi-property soil mapping
from multi-coil FDEM (DUALEM) surveys.

    config     one Config object drives every experiment
    data       cores matched to their nearest sounding, 24 input features, EC_w
    forward    differentiable layered-earth FDEM forward model (port of Pair1D)
    physics    Fu et al. (2021) mixing and the physics-consistency loss
    models     local MLP, GCN and the inductive graph operator
    train      cross-validation trainer, deep ensemble, map inference
    benchmark  evaluation protocols and the eleven baselines of the paper
    geostat    variogram fitting and kriging used by two baselines
"""

__all__ = ["config", "data", "forward", "physics", "models", "train", "benchmark", "geostat"]
