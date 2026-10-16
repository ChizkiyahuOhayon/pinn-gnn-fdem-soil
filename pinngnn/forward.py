"""Differentiable 1-D layered-earth forward model for loop-loop FDEM sensors.

A batched, complex-valued PyTorch port of the quasi-analytical solution in
FDEM.Modeling.Pair1D (Hanssens et al., 2019, Ghent University): the same
reflection-coefficient recursion, the same Guptasarma & Singh Hankel filters and
the same field normalisation, so it agrees with the reference to round-off
(tests/test_forward.py). Gradients flow from the predicted apparent
conductivities back into the layer conductivities.

Conventions follow FDEM: z points down, the sensor sits at height h and the
receiver at (s, 0, -h). HCP is the ZZ coil pair, PRP the ZX pair. Responses are
secondary fields normalised by the free-space HCP primary field; forward()
returns them as McNeill (1980) LIN apparent conductivities, the quantity a
DUALEM records.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from . import _hankel

MU0 = 4e-7 * np.pi
EPS0 = 8.8541878128e-12


@dataclass(frozen=True)
class Coil:
    """One transmitter-receiver pair of a loop-loop sensor."""

    name: str
    spacing: float  # m
    orientation: str  # "HCP" (ZZ) or "PRP" (ZX)
    freq: float = 9000.0  # Hz

    @property
    def omega(self):
        return 2 * np.pi * self.freq


def _dualem(*pairs):
    return tuple(Coil(name, s, name[:3]) for name, s in pairs)


INSTRUMENTS = {
    "DUALEM-21S": _dualem(("HCP1", 1.0), ("PRP1", 1.1), ("HCP2", 2.0), ("PRP2", 2.1)),
    "DUALEM-21HS": _dualem(("HCPH", 0.5), ("PRPH", 0.6), ("HCP1", 1.0), ("PRP1", 1.1),
                           ("HCP2", 2.0), ("PRP2", 2.1)),
    "DUALEM-421S": _dualem(("HCP1", 1.0), ("PRP1", 1.1), ("HCP2", 2.0), ("PRP2", 2.1),
                           ("HCP4", 4.0), ("PRP4", 4.1)),
}


def _filter(order, spacing):
    """Hankel filter abscissae lam_i and weights w_i / r for J0 or J1."""
    a, s, w = (_hankel.J0_A, _hankel.J0_S, _hankel.J0_W) if order == 0 else \
              (_hankel.J1_A, _hankel.J1_S, _hankel.J1_W)
    lam = 10.0 ** (a + np.arange(w.size) * s) / spacing
    return lam, w / spacing


class LayeredEarth(nn.Module):
    """Layer conductivities -> McNeill apparent conductivity of every coil.

    thickness: thicknesses (m) of the N-1 finite layers; layer N is the basement.
    forward(sigma) maps sigma (B, N) in S/m to ECa (B, C) in mS/m.
    learn_height makes the sensor height a trainable parameter, for surveys that
    did not record it.
    """

    MIN_HEIGHT = 0.05  # m; no sled-mounted sensor sits lower
    TOL = 1e-12  # filter terms below TOL * the largest term (at MIN_HEIGHT) are dropped

    def __init__(self, coils, thickness, height, learn_height=False):
        super().__init__()
        self.coils = tuple(coils)
        terms = []
        for coil in self.coils:
            # secondary field: int rTE e^{-2 u0 h} lam^3/u0 J0  (HCP)  or  int rTE e^{-2 u0 h} lam^2 J1  (PRP)
            order = {"HCP": 0, "PRP": 1}[coil.orientation]
            l, w = _filter(order, coil.spacing)
            u = np.sqrt(l ** 2 - coil.omega ** 2 * MU0 * EPS0 + 0j)
            k = (l ** 3 / u if order == 0 else l ** 2) * w
            # |rTE| <= 1, so a term's size is bounded by its kernel at the lowest admissible height
            size = np.abs(k * np.exp(-2 * u * self.MIN_HEIGHT))
            keep = size > self.TOL * size.max()
            terms.append((l[keep], u[keep], k[keep]))
        n = max(t[0].size for t in terms)
        lam = np.ones((len(self.coils), n))
        u0 = np.ones((len(self.coils), n), complex)
        kernel = np.zeros((len(self.coils), n), complex)  # filter-weighted kernel at h = 0, rTE excluded
        primary = np.zeros(len(self.coils), complex)
        for c, (coil, (l, u, k)) in enumerate(zip(self.coils, terms)):
            lam[c, : l.size], u0[c, : l.size], kernel[c, : l.size] = l, u, k
            # free-space HCP primary field: int lam^3/u0 J0(lam s) dlam
            l0, w0 = _filter(0, coil.spacing)
            primary[c] = np.sum(l0 ** 3 / np.sqrt(l0 ** 2 - coil.omega ** 2 * MU0 * EPS0 + 0j) * w0)
        self.register_buffer("lam", torch.tensor(lam))
        self.register_buffer("u0", torch.tensor(u0))
        self.register_buffer("kernel", torch.tensor(kernel))
        h = torch.tensor(float(height), dtype=torch.float64)
        if learn_height:
            self.height = nn.Parameter(h)
        else:
            self.register_buffer("height", h)
        self.register_buffer("primary", torch.tensor(primary))
        self.register_buffer("thickness", torch.tensor(np.asarray(thickness, float)))
        omega = np.array([c.omega for c in self.coils])
        self.register_buffer("omega", torch.tensor(omega))
        # McNeill LIN: ECa [mS/m] = QP [ppm] * 4 / (mu0 omega s^2) / 1e3
        s = np.array([c.spacing for c in self.coils])
        self.register_buffer("lin", torch.tensor(4 / (MU0 * omega * s ** 2) / 1e3))

    def reflection(self, sigma):
        """TE reflection coefficient rTE(lam) for every coil: (B, N) -> (B, C, L)."""
        sigma = sigma.to(torch.float64)[:, :, None, None]  # (B, N, 1, 1)
        omega = self.omega[:, None]  # (C, 1)
        lam2 = self.lam ** 2  # (C, L)
        u = torch.sqrt(lam2 - omega ** 2 * MU0 * EPS0 + 1j * omega * MU0 * sigma)  # (B, N, C, L)
        y = u[:, -1]
        for i in range(sigma.shape[1] - 2, -1, -1):  # surface-admittance recursion, bottom up
            ud = u[:, i] * self.thickness[i]
            th = torch.tanh(torch.complex(ud.real.clamp(max=30.0), ud.imag))  # tanh saturates; avoid cosh overflow
            y = u[:, i] * (y + u[:, i] * th) / (u[:, i] + y * th)
        u0 = torch.sqrt(lam2 - omega ** 2 * MU0 * EPS0 + 0j)
        return (u0 - y) / (u0 + y)

    def response(self, sigma):
        """Normalised secondary field H/Hp (complex, (B, C)); IP = real, QP = imag."""
        kernel = self.kernel * torch.exp(-2 * self.u0 * self.height.clamp_min(self.MIN_HEIGHT))
        return (self.reflection(sigma) * kernel).sum(-1) / self.primary

    def forward(self, sigma):
        """sigma (B, N) S/m -> McNeill ECa (B, C) mS/m."""
        return (self.response(sigma).imag * 1e6 * self.lin).to(sigma.dtype)
