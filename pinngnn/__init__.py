"""
pinngnn — Physics-Informed Graph Neural Network for FDEM soil property mapping.

Refactored, local-Mac-friendly reimplementation of the PINN-GNN pipeline
described in paper/main.tex. Key improvements over the original Colab code:

  * A *truly differentiable* physics core (pinngnn.physics): a torch
    implementation of the Wait-1982 Maxwell 1-D forward operator and the
    Fu-et-al.-2021 pedophysical mixing model. Gradients flow from the physics
    residual into the predicted soil properties — no detached "0.05*x+0.1" proxy.

  * A genuinely useful, leakage-free GNN: during LOO-CV the held-out node is
    excluded from training, then connected to its k nearest *training*
    neighbours at inference so it actually receives spatial context (its label
    is never used). See pinngnn.train.

  * Clean separation of config / data / physics / models / train / baselines.
"""

__all__ = [
    "config",
    "data",
    "physics",
    "models",
    "train",
    "baselines",
]
