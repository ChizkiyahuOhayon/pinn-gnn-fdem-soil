"""
physics.py — differentiable electromagnetic + pedophysical forward operators.

This is the "truly differentiable PINN" core. Everything that touches the
network's predictions is implemented in pure torch (including complex-valued
Hankel integration), so autograd carries gradients from the physics residual
all the way back into the predicted soil properties.

Three operators:

  1. fu2021_sigma(theta, clay, rho_b, ecw)  -> bulk EC  (Fu et al. 2021)
        A generalised Archie mixing model linking soil state to bulk
        conductivity. Differentiable closed form.

  2. maxwell_forward(sigma, s, ori)         -> QP response (ppm)
        Wait (1982) 1-D Maxwell forward for a homogeneous half-space below an
        air gap, evaluated by Hankel transform. Complex torch arithmetic;
        Bessel weights J0/J1 are precomputed (they depend only on lambda*s).
        Validated numerically against the NumPy reference in ../physics.py.

  3. lin_eca(qp_ppm, s)                      -> apparent EC  (McNeill 1980 LIN)
        Low-induction-number linear inversion of a QP channel to ECa. Used to
        bring measured QP and predicted sigma into the same physical units.

The training loss `physics_residual` chains 1 -> 2 -> 3: predicted soil props
become a bulk EC, the EC is pushed through the Maxwell forward to synthetic QP,
that QP is mapped to ECa and compared against the ECa observed from the *real*
measured HCP channels. Replaces the original detached "0.05*x + 0.1" proxy.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.special import j0 as _j0_np, j1 as _j1_np

# ── physical constants ─────────────────────────────────────────────────────
MU0 = 4 * np.pi * 1e-7
EPS0 = 8.854187817e-12
FREQ = 9000.0                # DUALEM operating frequency (Hz)
OMEGA = 2 * np.pi * FREQ
HEIGHT = 0.165               # instrument height above ground (m)
RHO_P = 2.65                 # mineral particle density (g/cm3)

# Hankel integration grid (log-spaced lambda). 160 points balances accuracy and
# speed for the per-epoch forward evaluation.
_N_LAMBDA = 160
_LAMBDAS_NP = np.logspace(-2.5, 2.5, _N_LAMBDA)


# ════════════════════════════════════════════════════════════════════════════
# 1. Pedophysical model (Fu et al. 2021)
# ════════════════════════════════════════════════════════════════════════════
def fu2021_sigma(theta, clay_pct, rho_b, ecw, rho_p: float = RHO_P):
    """
    Bulk EC (S/m) from soil state. Torch, fully differentiable.

        sigma = ecw * theta^2 + theta * Phi * (0.654*c/(100-c) + 0.018)
        Phi   = 1 - rho_b / rho_p          (porosity)

    All inputs are torch tensors in physical units; clamps keep arguments in a
    physically admissible range so gradients stay finite during early training.
    """
    theta = theta.clamp(0.01, 0.70)
    clay = clay_pct.clamp(0.1, 95.0)
    rho_b = rho_b.clamp(0.5, 2.6)
    ecw = ecw.clamp(1e-3, 5.0)
    phi = 1.0 - rho_b / rho_p
    surf = 0.654 * clay / (100.0 - clay + 1e-6) + 0.018
    return ecw * theta**2 + theta * phi * surf


# ════════════════════════════════════════════════════════════════════════════
# 2. Maxwell 1-D forward (differentiable, homogeneous half-space)
# ════════════════════════════════════════════════════════════════════════════
class MaxwellForward(torch.nn.Module):
    """
    Differentiable QP forward for a set of fixed coil geometries.

    Construct once with the (s, orientation) list for a site; calling it on a
    batch of conductivities returns the QP (ppm) for every coil. Bessel weights
    are cached as buffers so each forward is just complex tensor algebra.
    """

    def __init__(self, coil_geom, eps_r: float = 10.0, height: float = HEIGHT):
        super().__init__()
        self.eps_r = eps_r
        self.height = height
        lam = _LAMBDAS_NP
        self.register_buffer("lam", torch.tensor(lam, dtype=torch.float64))
        # kernel lambda^2 * exp(-2*lambda*h) (real, geometry-independent)
        self.register_buffer(
            "ker", torch.tensor(lam**2 * np.exp(-2 * lam * height), dtype=torch.float64)
        )
        # per-coil Bessel weight J_nu(lambda * s) and the s^3/2 prefactor
        bessel, pref = [], []
        for s, ori in coil_geom:
            jn = _j0_np(lam * s) if ori == "HCP" else _j1_np(lam * s)
            bessel.append(jn)
            # Ward & Hohmann: Hs/Hp = -s^3 * integral(R lam^2 e^{-2 lam h} J_nu) —
            # no 1/2. The former s^3/2 halved every response (validated against
            # Pair1D 2026-07-14); measured-vs-predicted ECa then carried a
            # constant -log(2) bias inside the physics residual.
            pref.append(s**3)
        self.register_buffer("bessel", torch.tensor(np.array(bessel), dtype=torch.float64))
        self.register_buffer("pref", torch.tensor(np.array(pref), dtype=torch.float64))

    def forward(self, sigma: torch.Tensor) -> torch.Tensor:
        """
        sigma: (B,) real conductivities (S/m) -> QP: (B, n_coils) in ppm.
        Differentiable w.r.t. sigma.
        """
        sigma = sigma.to(torch.float64).reshape(-1, 1)              # (B,1)
        lam = self.lam.reshape(1, -1)                               # (1,L)
        # complex wavenumber^2 in the half-space
        k2 = 1j * OMEGA * MU0 * (sigma + 1j * OMEGA * EPS0 * self.eps_r)  # (B,1) cplx
        u1 = torch.sqrt(lam.to(torch.complex128) ** 2 + k2)        # (B,L)
        u1 = torch.where(u1.real < 0, -u1, u1)                     # decaying branch
        u0 = lam.to(torch.complex128)                              # air: k~0
        R = (u0 - u1) / (u0 + u1)                                  # TM reflection (B,L)

        ker = self.ker.reshape(1, 1, -1)                           # (1,1,L)
        bess = self.bessel.unsqueeze(0)                            # (1,C,L)
        integrand = R.unsqueeze(1) * ker * bess                    # (B,C,L)
        ratio = torch.trapezoid(integrand, self.lam, dim=-1)       # (B,C) cplx
        ratio = ratio * self.pref.reshape(1, -1)
        qp = ratio.imag * 1e6                                      # ppm
        return qp.to(torch.float32)

    def forward_qp_ip(self, sigma: torch.Tensor):
        """Return (QP, IP) each (B, n_coils) in ppm — for synthesising full EM."""
        sigma = sigma.to(torch.float64).reshape(-1, 1)
        lam = self.lam.reshape(1, -1)
        k2 = 1j * OMEGA * MU0 * (sigma + 1j * OMEGA * EPS0 * self.eps_r)
        u1 = torch.sqrt(lam.to(torch.complex128) ** 2 + k2)
        u1 = torch.where(u1.real < 0, -u1, u1)
        u0 = lam.to(torch.complex128)
        R = (u0 - u1) / (u0 + u1)
        integrand = R.unsqueeze(1) * self.ker.reshape(1, 1, -1) * self.bessel.unsqueeze(0)
        ratio = torch.trapezoid(integrand, self.lam, dim=-1) * self.pref.reshape(1, -1)
        return (ratio.imag * 1e6).to(torch.float32), (ratio.real * 1e6).to(torch.float32)


# ════════════════════════════════════════════════════════════════════════════
# 3. McNeill (1980) LIN apparent conductivity
# ════════════════════════════════════════════════════════════════════════════
_LIN_COEF = 4.0 / (MU0 * OMEGA)  # ECa = QP[ppm]*1e-6 * 4/(mu0 w s^2)


def lin_eca(qp_ppm: torch.Tensor, s) -> torch.Tensor:
    """Torch LIN inversion: QP (ppm) -> ECa (S/m). Differentiable in qp."""
    if not torch.is_tensor(s):
        s = torch.as_tensor(s, dtype=qp_ppm.dtype, device=qp_ppm.device)
    return qp_ppm * 1e-6 * _LIN_COEF / (s**2)


def lin_eca_np(qp_ppm: float, s: float) -> float:
    """NumPy scalar version used during data preprocessing."""
    return float(qp_ppm) * 1e-6 * _LIN_COEF / (s**2)


# ════════════════════════════════════════════════════════════════════════════
# Physics residual used in the training loss
# ════════════════════════════════════════════════════════════════════════════
def ecw_from_iperm(iperm: torch.Tensor) -> torch.Tensor:
    """
    Map predicted imaginary permittivity (HydraProbe proxy) to a plausible
    pore-water conductivity (S/m). Monotone, positive, bounded to 0.01-1.0 S/m
    which spans fresh-to-saline pore water — the coarse link acknowledged as a
    limitation in the paper, kept differentiable here.
    """
    return (iperm.clamp(1.0, 100.0)) * 0.01


def predicted_sigma(pred_raw: torch.Tensor) -> torch.Tensor:
    """Predicted bulk EC (S/m) from a (B,5) prediction, via Fu 2021."""
    theta, clay, rho_b = pred_raw[:, 0], pred_raw[:, 2], pred_raw[:, 3]
    ecw = ecw_from_iperm(pred_raw[:, 4])
    return fu2021_sigma(theta, clay, rho_b, ecw).clamp(1e-3, 10.0)


class PhysicsLoss(torch.nn.Module):
    """
    Differentiable physics-consistency loss over the two survey sites.

    Holds one MaxwellForward per site (HCP coil geometry differs by instrument)
    and compares the apparent conductivity predicted from the network's soil-
    property outputs against the apparent conductivity measured in the field.

    mode:
      'maxwell' : sigma_fu -> Maxwell QP -> LIN ECa,   vs observed ECa
      'lin'     : sigma_fu (LIN-level) directly        vs observed ECa
      'off'     : returns 0

    Comparison is an MSE in log1p(ECa) space — scale-robust across the saline
    coastal site and the freshwater inland site (an order-of-magnitude apart).
    """

    def __init__(self, coil_geom_by_site: dict, site1_key: str, mode: str = "maxwell"):
        super().__init__()
        self.mode = mode
        self.site1_key = site1_key
        self.forwards = torch.nn.ModuleDict(
            {site: MaxwellForward(geom) for site, geom in coil_geom_by_site.items()}
        )

    def forward(self, pred_raw, eca_obs, coil_s, site1_mask):
        """
        pred_raw   : (B,5) physical-unit predictions
        eca_obs    : (B,K) observed ECa (S/m) from K HCP coils
        coil_s     : (B,K) HCP coil separations (m)
        site1_mask : (B,) bool, True where the row belongs to site1_key
        """
        if self.mode == "off":
            return pred_raw.new_zeros(())
        sigma = predicted_sigma(pred_raw)                       # (B,)
        if self.mode == "lin":
            eca_pred = sigma.unsqueeze(1).expand_as(eca_obs)
        elif self.mode == "maxwell":
            eca_pred = eca_obs.new_zeros(eca_obs.shape)
            for site, mf in self.forwards.items():
                m = site1_mask if site == self.site1_key else ~site1_mask
                if m.any():
                    qp = mf(sigma[m]).abs()                     # (n,K) ppm
                    eca_pred = eca_pred.index_put(
                        (m.nonzero(as_tuple=True)[0],),
                        lin_eca(qp, coil_s[m]).clamp(1e-3, 10.0),
                    )
        else:
            raise ValueError(f"unknown physics mode: {self.mode}")
        # Compare in natural-log conductivity space. Soil ECa spans orders of
        # magnitude (~1e-3 to ~1e-2 S/m here), so log1p(ECa) ~ ECa ~ 0 makes the
        # residual numerically inert (gradient ~1e-3); log() restores a
        # scale-invariant, well-conditioned signal that autograd can act on.
        eca_obs = eca_obs.clamp(1e-3, 10.0)
        return torch.mean((torch.log(eca_pred) - torch.log(eca_obs)) ** 2)
