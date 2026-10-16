"""Unit tests for the PINN-GNN building blocks that the paper's numbers rest on."""

import numpy as np
import pytest
import torch

from pinngnn.benchmark import mendoza_splits
from pinngnn.data import pore_water_ec
from pinngnn.models import PINNGNN, attach_nodes, build_knn_adj
from pinngnn.physics import LAYERS, PhysicsLoss, fu2021_sigma


def test_attached_nodes_do_not_change_training_embeddings():
    rng = np.random.default_rng(0)
    xy, xy_new = rng.uniform(0, 100, (20, 2)), rng.uniform(0, 100, (7, 2))
    adj = build_knn_adj(xy)
    net = PINNGNN(24).eval()
    x = torch.randn(27, 24)
    with torch.no_grad():
        alone = net(x[:20], adj)
        attached = net(x, attach_nodes(adj, xy, xy_new))[:20]
    torch.testing.assert_close(alone, attached)


def test_attached_nodes_never_see_each_other():
    rng = np.random.default_rng(1)
    xy, xy_new = rng.uniform(0, 100, (10, 2)), rng.uniform(0, 100, (5, 2))
    op = attach_nodes(build_knn_adj(xy), xy, xy_new).to_dense()
    block = op[10:, 10:]
    torch.testing.assert_close(block, torch.diag(torch.diagonal(block)))
    torch.testing.assert_close(op.sum(1)[10:], torch.ones(5))  # each new row is an average


def test_physics_loss_is_differentiable_and_zero_for_its_own_forward():
    loss = PhysicsLoss()
    top = torch.tensor([[0.30, 20.0, 25.0, 1.30, 0.15]], requires_grad=True)
    sub = torch.tensor([[0.35, 18.0, 28.0, 1.40, 0.16]])
    sigma = torch.stack([fu2021_sigma(*top[:, [0, 2, 3, 4]].T), fu2021_sigma(*sub[:, [0, 2, 3, 4]].T),
                         loss.log_deep[0].exp().reshape(1)], 1).double()
    eca = loss.forwards[0](sigma).float().detach()
    value = loss(top, sub, eca, torch.tensor([0]))
    assert value.item() < 1e-10
    loss(top * 1.1, sub, eca, torch.tensor([0])).backward()
    assert top.grad is not None and torch.isfinite(top.grad).all()
    assert len(LAYERS) == 2


def test_pore_water_ec_is_positive_and_monotone_in_loss():
    rperm = np.full(3, 20.0)
    ecw = pore_water_ec(rperm, np.array([5.0, 20.0, 60.0]))
    assert (ecw > 0).all() and (np.diff(ecw) > 0).all()


def test_mendoza_splits_hold_out_30_percent_of_every_layer():
    site = np.repeat(["middelkerke", "proefhoeve"], 30)
    depth = np.tile(np.repeat([10, 50], 15), 2)
    splits = mendoza_splits(site, depth, n=5)
    for tr, te in splits:
        assert len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == 60
        for s in ("middelkerke", "proefhoeve"):
            for d in (10, 50):
                assert ((site[te] == s) & (depth[te] == d)).sum() == 5
    assert not np.array_equal(splits[0][1], splits[1][1])


@pytest.mark.parametrize("sigma", [0.01, 0.1])
def test_uniform_earth_reads_its_conductivity(sigma):
    """Low induction number: a uniform earth reads ~sigma on the 1 m and 2 m HCP coils of the
    DUALEM-21HS (the 0.5 m coil reads lower because the sled lifts it 0.165 m off the ground)."""
    fwd = PhysicsLoss().forwards[1]
    eca = fwd(torch.full((1, 3), sigma, dtype=torch.float64)).numpy()[0]
    np.testing.assert_allclose(eca[[2, 4]], sigma * 1e3, rtol=0.15)
