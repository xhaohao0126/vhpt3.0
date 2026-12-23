"""CPU regression checks for the paired geometry and analysis."""
import math

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from evaluate_paired import SEEDS, ev, paired, train


@pytest.mark.parametrize("mode", ["legacy", "angles_only", "aligned"])
def test_projection_and_gradient(mode):
    n, detectors, count = 17, 27, 13
    op = train.DifferentiableFBP(n, detectors, count, geometry=mode, normalize_output=False)
    sino = torch.randn(3, 1, detectors, count, generator=torch.Generator().manual_seed(9), requires_grad=True)
    result = op.backproject(sino)
    rows, cols = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    slow = torch.zeros_like(result)
    for k in range(count):
        theta = k * math.pi / (count-1 if mode == "legacy" else count)
        t = (cols - (n-1)/2) * math.cos(theta) + (rows - (n-1)/2) * math.sin(theta)
        # Reference in detector indices, always using endpoint coordinates.
        pos = (detectors-1)/2 + t * (detectors/n if mode == "aligned" else (detectors-1)/(n-1))
        grid = torch.stack((torch.zeros_like(pos), 2*pos/(detectors-1)-1), dim=-1)
        slow += F.grid_sample(sino[..., k:k+1], grid.expand(3, -1, -1, -1), align_corners=True)
    slow *= math.pi/count
    torch.testing.assert_close(result, slow, rtol=1e-5, atol=1e-5)
    grad = torch.autograd.grad(result.square().sum(), sino)[0]
    expected = torch.autograd.grad(slow.square().sum(), sino)[0]
    torch.testing.assert_close(grad, expected, rtol=1e-4, atol=5e-5)


def test_no_label_leakage():
    x = np.array([[1., 2.], [3., 4.]])
    y = ev.normalize_like_training(x)
    np.testing.assert_array_equal(y, ev.normalize_like_training(x, x * 9))
    np.testing.assert_array_equal(y, train.Step2MatDataset._normalize01(x))


def test_beta_zero_and_nonzero():
    gen = torch.Generator().manual_seed(3)
    x = torch.rand(2, 1, 27, 13, generator=gen, requires_grad=True)
    ref = torch.rand(x.shape, generator=gen)
    mu = torch.rand(2, 1, 17, 17, generator=gen)
    grads = []
    for beta in [0, 0.01]:
        loss_fn = train.CompositePhysicsLoss(beta=beta, image_size=17, detector_count=27, angle_count=13)
        loss, _ = loss_fn(x, ref, mu)
        grads.append(torch.autograd.grad(loss, x)[0])
    torch.testing.assert_close(grads[0], 2*(x-ref)/ref.numel())
    assert (grads[1] - grads[0]).norm() > 0


def test_bootstrap_groups_by_case():
    rows = []
    for i in range(50):
        for arm in ["R", "A", "B", "C"]:
            for seed in (SEEDS if arm in ["A", "B"] else [0]):
                value = (seed - SEEDS[0]) * 0.01 if arm == "B" else 0
                rows.append(dict(case_id=str(i), arm=arm, seed=seed, psnr=value, ssim=value, sino_mse=value))
    _, means, stats, _ = paired(rows, "OOD", dict(bootstrap_seed=0, bootstrap_samples=100))
    assert len(means) == 50
    for row in stats:
        if row["seed"] == "mean":
            assert row["ci_low"] == pytest.approx(0.01) == row["ci_high"]
            assert row["improved"] == (0 if row["metric"] == "sino_mse" else 50)
