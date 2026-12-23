"""Batched frozen-weight FBP scoring and validation gradient diagnostics."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from calibrate_fbp import DEVICE, RUNS, digest, ev, table, train, write_json
from evaluate_paired import load_models, read
from generate_shift import ROOT, sha
from train_paired import SEEDS, cache
from train_sensitivity import OUT, PLANS, location, verified_model, verify_inputs


def norm(x):
    lo = x.amin((2, 3), keepdim=True)
    return (x - lo) / (x.amax((2, 3), keepdim=True) - lo + 1e-8)


def ssim(x, y, kernel):
    # Match SSIMLoss, retaining one score per image.
    a, b, aa, bb, ab = F.conv2d(torch.cat((x, y, x*x, y*y, x*y)), kernel, padding=5).chunk(5)
    num = (2*a*b + .0001) * (2*(ab - a*b) + .0009)
    den = (a*a + b*b + .0001) * (aa - a*a + (bb - b*b) + .0009)
    return (num / (den + 1e-8)).mean((1, 2, 3))


@torch.no_grad()
def score(nets, inputs, labels, out):
    op = train.DifferentiableFBP().to(DEVICE)
    kernel = train.SSIMLoss().kernel.to(DEVICE)
    rows = []
    for start in range(0, len(labels), 8):
        sl = slice(start, start+8)
        x, y, ref = [inputs[k][sl].to(DEVICE) for k in ("sino_blur", "sino_clean", "mu")]
        for name, model in nets.items():
            sino = model(x)
            img = norm(op(sino))
            result = torch.stack([ssim(img, norm(ref), kernel),
                                  -10 * (img-norm(ref)).square().mean((1,2,3)).log10(),
                                  (sino-y).square().mean((1,2,3))], dim=1).cpu().numpy()
            assert np.isfinite(result).all()
            if start == 0:
                a, b = img[0,0].cpu().numpy(), ref[0,0].cpu().numpy()
                np.testing.assert_allclose(result[0,:2], [ev.calculate_ssim(a,b), ev.calculate_psnr(a,b)],
                                           atol=5e-5, rtol=1e-6)
            for label, (s,p,m) in zip(labels[sl], result):
                rows.append(dict(**label, model=name, ssim=float(s), psnr=float(p), sino_mse=float(m)))
    assert len(rows) == len(nets)*len(labels)
    table(out, rows)
    return rows


def gradients(name, net, val):
    beta, loss = PLANS[name]
    fn = train.CompositePhysicsLoss(beta=beta, physics_metric=loss).to(DEVICE)
    net.eval()
    for i in range(0, 100, 4):
        sl = slice(i, i+4)
        prediction = net(val["sino_blur"][sl])
        data = fn.data_loss_fn(prediction, val["sino_clean"][sl])
        image = fn.compute_physics_loss(fn.fbp(prediction), val["mu"][sl])
        def vector(value, retain):
            grads = torch.autograd.grad(value, tuple(net.parameters()), retain_graph=retain)
            return torch.cat([g.flatten() for g in grads])
        g = vector(data, True)
        h = vector(image, False)
        assert g.norm() > 0 and h.norm() > 0 and torch.isfinite(g).all() and torch.isfinite(h).all()
        yield dict(model=name, first_case=i+1, data_norm=float(g.norm()), image_norm=float(h.norm()),
                   weighted_norm=float(beta*h.norm()), ratio=float(beta*h.norm()/g.norm()),
                   cosine=float(F.cosine_similarity(g, h, dim=0)))


def validation(out):
    ref, _ = verify_inputs()
    assert read(OUT / "protocol.json")["script"] == digest(Path(__file__).with_name("train_sensitivity.py"))
    nets = {name:verified_model(OUT, name, ref) for name in PLANS}
    val = cache("val")
    labels = [dict(case=f"val_{i+1:03d}") for i in range(100)]
    out.mkdir(exist_ok=False)
    rows = score(nets, val, labels, out / "scores.csv")
    grads = [g for name, net in nets.items() for g in gradients(name, net, val)]
    table(out / "gradients.csv", grads)
    summary = []
    for arm, (beta, metric) in PLANS.items():
        means = {k: np.mean([r[k] for r in rows if r["model"] == arm]) for k in ("ssim","psnr","sino_mse")}
        medians = {k: np.median([r[k] for r in grads if r["model"] == arm])
                   for k in ("data_norm","weighted_norm","ratio","cosine")}
        log = read(location(OUT, arm) / "training_log.json")
        assert len(log["history"]) == 20
        np.testing.assert_allclose(means["sino_mse"], log["history"][-1]["val_sino_mse"], rtol=1e-4)
        summary.append(dict(model=arm, beta=beta, metric=metric, **means, **medians))
    table(out / "summary.csv", summary)
    print("Validation leader", max(summary, key=lambda r: r["ssim"]))


def shift_scores(out):
    protocol = read(ROOT / "protocol.json")
    assert protocol["cases"] == digest(ROOT / "cases.csv")
    assert protocol["script"] == digest(Path(__file__).with_name("generate_shift.py"))
    with (ROOT / "cases.csv").open() as f:
        manifest = list(csv.DictReader(f))
    assert len(manifest) == 1400
    arrays = {"sino_clean": [], "sino_blur": [], "mu": []}
    labels = []
    for case in sorted({row["case"] for row in manifest}):
        with np.load(ROOT / f"{case}.npz") as data:
            mu, y = data["mu"], data["clean"]
            for row in (r for r in manifest if r["case"] == case):
                x = data[row["condition"]]
                assert (sha(mu),sha(y),sha(x)) == (row["mu_hash"],row["clean_hash"],row["input_hash"])
                labels.append({k:row[k] for k in ("case","group","condition")})
                for key, a in zip(arrays, (y,x,mu)):
                    arrays[key].append(train.Step2MatDataset._normalize01(a))
    dataset = {k:torch.from_numpy(np.stack(v)[:, None]) for k,v in arrays.items()}
    nets = {f"{a}_{s}":model for (s,a),model in load_models(RUNS).items()}
    for name in nets:
        path = RUNS / name
        assert read(path / "completed.json")["sha256"] == digest(path / "last_model.pt")
    out.mkdir(exist_ok=False)
    scores = score(nets, dataset, labels, out / "scores.csv")
    print("Scored", len(scores))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["validation","shift"])
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    folder = args.out or OUT / args.mode
    torch.set_num_threads(2)
    train.set_seed(SEEDS[0])
    (validation if args.mode == "validation" else shift_scores)(folder)
    write_json(folder / "audit.json", dict(script=digest(Path(__file__)), scores=digest(folder / "scores.csv")))
