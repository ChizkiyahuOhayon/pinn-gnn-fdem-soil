"""
physics.py — the differentiable physics-consistency loss of PINN-GNN.

For every sounding in a training batch the network predicts the topsoil (10 cm)
and subsoil (50 cm) state. The loss asks whether that predicted soil would have
produced the apparent conductivities the DUALEM recorded there:

    soil state --Fu et al. (2021)--> bulk EC per layer
               --layered-earth forward (pinngnn.forward)--> LIN ECa of all six coils
               <--log residual--> measured ECa

The earth is three layers: 0-0.3 m carries the topsoil prediction, 0.3-1.0 m the
subsoil prediction, and a basement below 1 m whose conductivity is learned per
field. A gain per field and coil stands for the instrument calibration that
Mendoza et al. (2025) obtain from ERT. Both are optimised with the network
weights from 50 mS/m and 1; on the UGent surveys they stay close to these
starting values.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .forward import INSTRUMENTS, LayeredEarth

HEIGHT = 0.165               # DUALEM sled height above ground (m), as in Mendoza et al.
RHO_P = 2.65                 # mineral particle density (g/cm3)
LAYERS = (0.3, 0.7)          # thicknesses (m) of the topsoil and subsoil layers
SITE_INSTRUMENT = {"middelkerke": "DUALEM-421S", "proefhoeve": "DUALEM-21HS"}


def fu2021_sigma(theta, clay_pct, rho_b, ecw, rho_p: float = RHO_P):
    """
    Bulk EC (S/m) from soil state (Fu et al., 2021). Torch, fully differentiable.

        sigma = ecw * theta^2 + theta * Phi * (0.654*c/(100-c) + 0.018)
        Phi   = 1 - rho_b / rho_p          (porosity)

    Clamps keep the inputs physically admissible so gradients stay finite while
    the network's early predictions are still far off.
    """
    theta = theta.clamp(0.01, 0.70)
    clay = clay_pct.clamp(0.1, 95.0)
    rho_b = rho_b.clamp(0.5, 2.6)
    ecw = ecw.clamp(1e-3, 5.0)
    phi = 1.0 - rho_b / rho_p
    surf = 0.654 * clay / (100.0 - clay + 1e-6) + 0.018
    return ecw * theta**2 + theta * phi * surf


def bulk_ec(pred: torch.Tensor) -> torch.Tensor:
    """(B, 5) predictions [theta, CEC, clay, rho_b, ECw] in physical units -> bulk EC (B,) in S/m."""
    return fu2021_sigma(pred[:, 0], pred[:, 2], pred[:, 3], pred[:, 4]).clamp(1e-4, 10.0)


class PhysicsLoss(nn.Module):
    """Mean squared log residual between forward-modelled and measured ECa over all coils."""

    def __init__(self, sites=tuple(SITE_INSTRUMENT), height: float = HEIGHT,
                 layered: bool = True, calibrate: bool = True):
        """layered=False collapses the earth to a half-space of the mean predicted
        conductivity; calibrate=False freezes the basement at 50 mS/m and all gains at 1."""
        super().__init__()
        self.sites, self.layered = tuple(sites), layered
        self.forwards = nn.ModuleList(
            LayeredEarth(INSTRUMENTS[SITE_INSTRUMENT[s]], LAYERS, height) for s in self.sites)
        n_coils = len(self.forwards[0].coils)
        self.log_deep = nn.Parameter(torch.zeros(len(self.sites)))          # basement EC, log S/m
        self.log_gain = nn.Parameter(torch.zeros(len(self.sites), n_coils))
        self.log_deep.requires_grad_(calibrate)
        self.log_gain.requires_grad_(calibrate)
        self.reset_parameters()

    def reset_parameters(self):
        """Fresh calibration for a new ensemble member: 50 mS/m basement, unit gains."""
        with torch.no_grad():
            self.log_deep.fill_(math.log(0.05))
            self.log_gain.zero_()

    def forward(self, top, sub, eca_obs, site_idx):
        """
        top, sub : (B, 5) predicted topsoil / subsoil states (physical units)
        eca_obs  : (B, C) measured LIN ECa (mS/m), coils in instrument order
        site_idx : (B,) index into self.sites
        """
        sig_top, sig_sub = bulk_ec(top), bulk_ec(sub)
        if not self.layered:
            sig_top = sig_sub = 0.5 * (sig_top + sig_sub)
        res = []
        for k, fwd in enumerate(self.forwards):
            m = site_idx == k
            if not m.any():
                continue
            deep = self.log_deep[k].exp().expand(int(m.sum())) if self.layered else sig_top[m]
            sigma = torch.stack([sig_top[m], sig_sub[m], deep], dim=1).double()
            eca = fwd(sigma).float().clamp_min(1e-2)                         # mS/m
            res.append(torch.log(eca) + self.log_gain[k] - torch.log(eca_obs[m].clamp_min(1e-2)))
        return torch.cat(res).pow(2).mean()
