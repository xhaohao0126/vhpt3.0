"""Case-level inference for the frozen sensitivity and perturbation study."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from generate_shift import RATIOS, conditions

BASE = Path("experiments/results/sensitivity_v1")
METRICS = ["ssim", "psnr", "sino_mse"]
SEEDS = [20260622, 20260623, 20260624]


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def output(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def stats(x, ids):
    lo, hi = np.percentile(x[ids].mean(axis=1), [2.5, 97.5])
    return dict(mean=x.mean(), low=lo, high=hi, median=np.median(x), positive=int((x>0).sum()))


def shifts(root):
    rows = read_csv(root / "scores.csv")
    index = {(r["case"],r["condition"],r["model"]):[float(r[k]) for k in METRICS] for r in rows}
    assert len(index) == len(rows) == 8400
    rng = np.random.default_rng(20261215)
    ids = rng.integers(0, 100, (10000, 100))
    ids2 = rng.integers(0, 100, (10000, 100))
    summaries, contrasts, values = [], [], {}
    for group in (0,1):
        for cond, _ in conditions(group):
            arr = np.array([[[index[f"G{group}_{i:03d}", cond, f"{a}_{s}"] for a in "AB"]
                               for s in SEEDS] for i in range(1,101)])
            assert np.isfinite(arr).all() and arr.shape == (100,3,2,3)
            for j, metric in enumerate(METRICS):
                a, b = arr[:,:,0,j], arr[:,:,1,j]
                delta = b - a
                x = values[group, cond, metric] = delta.mean(axis=1)
                summaries.append(dict(group=group, condition=cond, metric=metric,
                                      A=a.mean(), B=b.mean(), **stats(x, ids),
                                      **{str(s):d for s,d in zip(SEEDS, delta.mean(axis=0))}))
                if cond != "D0":
                    difference = x - values[group,"D0",metric]
                    contrasts.append(dict(effect=f"G{group}_{cond}-D0", metric=metric,
                                          **stats(difference, ids)))
    output(root / "effects.csv", contrasts)
    output(root / "summary.csv", summaries)
    independent = []
    for metric in METRICS:
        simple = values[0,"D1",metric] - values[0,"D0",metric]
        complex_ = values[1,"D1",metric] - values[1,"D0",metric]
        for tag, x, y in [("G1-G0_D0",values[1,"D0",metric],values[0,"D0",metric]),
                          ("G1-G0_D1",values[1,"D1",metric],values[0,"D1",metric]),
                          ("interaction", complex_, simple)]:
            lo, hi = np.percentile(x[ids].mean(1)-y[ids2].mean(1),[2.5,97.5])
            independent.append(dict(effect=tag,metric=metric,mean=x.mean()-y.mean(),low=lo,high=hi))
    output(root / "between.csv", independent)
    fig, axes = plt.subplots(1, 2, figsize=(11,4.4), layout="constrained")
    for ax,metric in zip(axes,METRICS):
        for factor in RATIOS:
            y = [values[0,k,metric].mean() for k in ("D0",factor+"_mid",factor+"_end")]
            ax.plot(range(3),y,"o-",label=factor)
        ax.set_xticks(range(3),["Baseline","Midpoint","Endpoint"])
        ax.set_title("B minus A    "+metric.upper())
        ax.grid(alpha=.2)
        ax.axhline(0, color="#555555", linewidth=.7)
    axes[1].legend(fontsize=8)
    fig.savefig(root / "perturbations.png", dpi=155)
    plt.close(fig)


def validation(root):
    summary = read_csv(root / "summary.csv")
    rows = read_csv(root / "scores.csv")
    idx = {(r["model"],r["case"]):r for r in rows}
    cases = sorted({r["case"] for r in rows})
    assert len(idx) == len(rows) == 700 and len(cases)==100
    ids = np.random.default_rng(20261215).integers(0,100,(10000,100))
    pairs = []
    for model in summary:
        name = model["model"]
        for ref in ("A","B"):
            if name == ref:
                continue
            for k in METRICS:
                d = np.array([float(idx[name,c][k])-float(idx[ref,c][k]) for c in cases])
                pairs.append(dict(model=name, reference=ref, metric=k, **stats(d, ids)))
    output(root / "contrasts.csv", pairs)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    weights = [r for r in summary if r["metric"] == "mse"]
    x = [r["beta"] for r in weights]
    for ax,k,title in zip(axes.flat, ["ssim","psnr","sino_mse","data_norm"],
                           ["FBP SSIM","FBP PSNR (dB)","Sinogram MSE","Parameter gradient norm"]):
        ax.plot(x, [float(r[k]) for r in weights], "o-", color="#225d96", label="Sinogram")
        if k == "data_norm":
            ax.plot(x, [float(r["weighted_norm"]) for r in weights], "o-", color="#b55023", label="Weighted FBP")
            ax.legend()
        ax.set_title(title)
        ax.grid(alpha=.25)
        ax.set_xlabel("Beta (discrete settings)")
    fig.savefig(root / "beta.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["shift","validation"])
    p.add_argument("--root", type=Path, default=BASE)
    args = p.parse_args()
    (validation if args.mode == "validation" else shifts)(args.root / args.mode)
