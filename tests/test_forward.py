"""pinngnn.forward against the Ghent FDEM reference solver (FDEM.Modeling.Pair1D)."""

import numpy as np
import pytest
import torch

FDEM = pytest.importorskip("FDEM", reason="reference solver of Hanssens et al. (2019); see README")
Initialize, Modeling = FDEM.Initialize, FDEM.Modeling

from pinngnn.forward import EPS0, INSTRUMENTS, LayeredEarth

THICK = (0.25, 0.25, 0.5, 1.0)  # four finite layers over a basement
HEIGHT = 0.165
# Pruning negligible Hankel terms costs ~1e-7 relative error; DUALEM noise is ~10% of a reading.
RTOL = 1e-6


def reference(instrument, sigma):
    """IP and QP (ppm) for every coil of `instrument` from Pair1D.

    Coil pairs are built directly: FDEM.Initialize.Instrument relies on
    np.core.defchararray, which NumPy 2 removed.
    """
    n = len(sigma)
    model = Initialize.Model(np.r_[THICK, 1.0][:n], np.zeros(n), np.asarray(sigma), np.full(n, EPS0))
    ip, qp = [], []
    for coil in INSTRUMENTS[instrument]:
        cc = Initialize.CoilConfiguration(HEIGHT, coil.freq, coil.spacing,
                                          {"HCP": "ZZ", "PRP": "ZX"}[coil.orientation], 1.0, 0.0)
        i, q = Modeling.Pair1D(cc, model).forward()
        ip.append(i)
        qp.append(q)
    return np.ravel(ip), np.ravel(qp)


@pytest.mark.parametrize("instrument", list(INSTRUMENTS))
@pytest.mark.parametrize("seed", range(3))
def test_matches_reference(instrument, seed):
    sigma = 10 ** np.random.default_rng(seed).uniform(-3, -0.5, len(THICK) + 1)  # 1 to 300 mS/m
    fwd = LayeredEarth(INSTRUMENTS[instrument], THICK, HEIGHT)
    h = fwd.response(torch.tensor(sigma)[None]).numpy()[0] * 1e6
    ip, qp = reference(instrument, sigma)
    np.testing.assert_allclose(h.imag, qp, rtol=RTOL)
    np.testing.assert_allclose(h.real, ip, atol=RTOL * np.abs(qp).max())


@pytest.mark.parametrize("height", [0.05, 0.3, 1.0])
def test_pruned_filter_matches_reference(height):
    """Dropping negligible Hankel terms stays exact across the admissible height range."""
    sigma = 10 ** np.random.default_rng(7).uniform(-3, -0.5, len(THICK) + 1)
    h = LayeredEarth(INSTRUMENTS["DUALEM-421S"], THICK, height).response(torch.tensor(sigma)[None])
    global HEIGHT
    saved, HEIGHT = HEIGHT, height
    try:
        ip, qp = reference("DUALEM-421S", sigma)
    finally:
        HEIGHT = saved
    np.testing.assert_allclose(h.numpy()[0].imag * 1e6, qp, rtol=RTOL)


def test_homogeneous_lin():
    """Low induction number: a uniform 5 mS/m earth reads ~5 mS/m on HCP coils near the ground."""
    fwd = LayeredEarth(INSTRUMENTS["DUALEM-21S"], THICK, height=LayeredEarth.MIN_HEIGHT)
    eca = fwd(torch.full((1, len(THICK) + 1), 0.005, dtype=torch.float64))
    np.testing.assert_allclose(eca.numpy()[0, ::2], 5.0, rtol=0.05)


def test_gradcheck():
    fwd = LayeredEarth(INSTRUMENTS["DUALEM-421S"], THICK, HEIGHT)
    sigma = torch.tensor([[0.01, 0.03, 0.02, 0.05, 0.04]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(fwd, (sigma,))


def test_learnable_height():
    """Height is a trainable parameter, and a different height changes the PRP response."""
    sigma = torch.full((1, len(THICK) + 1), 0.02, dtype=torch.float64)
    fwd = LayeredEarth(INSTRUMENTS["DUALEM-21S"], THICK, HEIGHT, learn_height=True)
    fwd(sigma).sum().backward()
    assert fwd.height.grad is not None and fwd.height.grad != 0
    lo = LayeredEarth(INSTRUMENTS["DUALEM-21S"], THICK, 0.1)(sigma)
    hi = LayeredEarth(INSTRUMENTS["DUALEM-21S"], THICK, 0.4)(sigma)
    assert (lo > hi).all()  # raising the sensor lowers every reading
