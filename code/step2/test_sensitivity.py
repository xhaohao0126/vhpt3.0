"""Regression checks for paired noise, scoring and contrast aggregation."""
import numpy as np
import torch

from evaluate_sensitivity import ssim, train
from generate_shift import conditions, degrade, RATIOS
from summarize_sensitivity import stats


def test_ssim_batch():
    rng = torch.Generator().manual_seed(1)
    x, y = [torch.rand(8,1,32,32,generator=rng) for _ in range(2)]
    loss = train.SSIMLoss()
    actual = ssim(x, y, loss.kernel)
    expected = torch.stack([1-loss(a[None],b[None]) for a,b in zip(x,y)])
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_perturbations():
    rng = np.random.default_rng(321)
    clean = rng.random((200,100),dtype=np.float32)
    settings = dict(conditions(0))
    assert len(settings) == 12 and len(dict(conditions(1))) == 2
    base, ref = degrade(clean, 42, settings["D0"])
    for label, factors in settings.items():
        x, p = degrade(clean, 42, factors)
        for k in p:
            np.testing.assert_allclose(p[k], ref[k]*factors.get(k,1))
        if label == "D0":
            np.testing.assert_array_equal(base,x)
        elif label != "D1":
            changed = [k for k in RATIOS if p[k] != ref[k]]
            assert changed == [label.split("_")[0]]
        else:
            assert factors == RATIOS


def test_paired_resampling():
    x = np.linspace(0.,1.,100)
    ids = np.random.default_rng(42).integers(0,100,(10000,100))
    paired = stats((x+.1)-x, ids)
    np.testing.assert_allclose([paired["low"],paired["high"]], .1)
    assert paired["positive"] == 100
