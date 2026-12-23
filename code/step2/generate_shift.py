"""Fresh disjoint shape/measurement perturbations for frozen-model diagnostics."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from generate_dataset import GeneratorConfig, generate_phantom, normalize01, radon_like_transform

ROOT = Path("experiments/results/sensitivity_v1/shifts")
SALT = 20261215
RATIOS = dict(detector=1.8, angle=1.8, drift=2., gaussian=2.5, peak=.25)


def conditions(group):
    yield "D0", dict.fromkeys(RATIOS, 1.)
    yield "D1", RATIOS
    if group == 0:
        for key, endpoint in RATIOS.items():
            for label, value in (("mid", (1+endpoint)/2), ("end", endpoint)):
                yield key+"_"+label, {**dict.fromkeys(RATIOS, 1.), key:value}


def degrade(clean, seed, factors):
    # Keep parameter draws and Gaussian noise independent of Poisson sampler consumption.
    cfg = GeneratorConfig()
    params, counts, noise = [np.random.default_rng([seed, i]) for i in range(3)]
    ranges = dict(detector=cfg.blur_sigma_detector_range, angle=cfg.blur_sigma_angle_range,
                  drift=cfg.baseline_drift_range, gaussian=cfg.gaussian_noise_range,
                  peak=cfg.poisson_peak_range)
    p = {k: float(params.uniform(*r))*factors[k] for k, r in ranges.items()}
    p["freq_d"], p["freq_a"] = map(float, params.uniform(.5, 2., size=2))
    blurred = ndimage.gaussian_filter(clean, (p["detector"], p["angle"]))
    drift = p["drift"] * (np.sin(np.linspace(0, 2*np.pi, 200)[:, None]*p["freq_d"])
                          + np.cos(np.linspace(0, 2*np.pi, 100)[None, :]*p["freq_a"]))
    expected = normalize01(blurred + drift.astype(np.float32)) * p["peak"]
    sampled = counts.poisson(expected).astype(np.float32) / p["peak"]
    x = normalize01(sampled + noise.normal(0., p["gaussian"], sampled.shape).astype(np.float32))
    return x, p


def sha(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def generate(out):
    out.mkdir(parents=True, exist_ok=False)
    with Path("experiments/qc/thesis_v1/cases.csv").open() as f:
        used = {r["mu_sha256"] for r in csv.DictReader(f)}
    assert len(used) == 1050
    rows = []
    for g in (0, 1):
        for i in range(100):
            sid = f"G{g}_{i+1:03d}"
            shape_seed = SALT + 1000*g + i
            noise_seed = shape_seed + 10000
            mu, meta = generate_phantom(np.random.default_rng(shape_seed), ood=bool(g))
            key = sha(mu)
            assert key not in used
            used.add(key)
            clean = radon_like_transform(mu, 100, 200)
            arrays = dict(mu=mu, clean=clean)
            for label, factors in conditions(g):
                x, params = degrade(clean, noise_seed, factors)
                assert np.isfinite(x).all() and x.shape == (200, 100) and x.min() == 0 and x.max() == 1
                arrays[label] = x
                rows.append(dict(case=sid, group=g, condition=label, shape_seed=shape_seed,
                                 noise_seed=noise_seed, objects=meta["num_objects"], **params,
                                 mu_hash=key, clean_hash=sha(clean), input_hash=sha(x)))
            np.savez(out / f"{sid}.npz", **arrays)
        print("Group", g, "complete", len(rows))
    assert len(rows) == len({r["input_hash"] for r in rows}) == 1400
    with (out / "cases.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    protocol = dict(seed=SALT, ratios=RATIOS, n_shapes=200, primary_inputs=400, extra_inputs=1000,
                    script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    cases=hashlib.sha256((out / "cases.csv").read_bytes()).hexdigest())
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT)
    generate(p.parse_args().out)
