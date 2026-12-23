"""Paired synthetic evaluation. Reconstruct R, C, and each frozen A/B model."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from calibrate_fbp import DATA, DEVICE, QC, RUNS, digest, ev, plt, table, train, write_json
from train_paired import ARMS, EPOCHS, SEEDS, check_data

METRICS = ("ssim", "psnr", "sino_mse")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_runs(root, qc):
    check_data(qc)
    protocol = read(root / "protocol.json")
    assert protocol["qc"] == digest(qc / "audit.json")
    assert protocol["script"] == digest(Path(__file__).with_name("train_paired.py"))
    assert protocol["arms"] == ARMS and protocol["seeds"] == list(SEEDS)
    histories = {}
    for seed in SEEDS:
        schedule = root / f"order_{seed}.npy"
        np.testing.assert_array_equal(np.sort(np.load(schedule)), np.tile(np.arange(800), (EPOCHS, 1)))
        configs = []
        for arm, beta in ARMS.items():
            folder = root / f"{arm}_{seed}"
            cfg = read(folder / "config.json")
            end = read(folder / "completed.json")
            log = read(folder / "training_log.json")
            assert cfg == log["config"] and cfg["order_sha256"] == digest(schedule)
            assert cfg["geometry"] == "aligned" and cfg["beta"] == beta and cfg["seed"] == seed
            assert end["sha256"] == digest(folder / "last_model.pt") and end["reload_equal"]
            assert end["epochs"] == EPOCHS and end["updates"] == 4000
            assert [rec["epoch"] for rec in log["history"]] == list(range(1, EPOCHS+1))
            histories[seed, arm] = log["history"]
            configs.append({k:v for k,v in cfg.items() if k not in ("arm", "beta")})
        assert configs[0] == configs[1]
    return histories


def load_models(root):
    models = {}
    for seed in SEEDS:
        for arm in ARMS:
            path = root / f"{arm}_{seed}" / "last_model.pt"
            model = ev.Step2TinyUNet(base_channels=16).to(DEVICE)
            model.load_state_dict(ev.load_state_dict(path, DEVICE), strict=True)
            models[seed, arm] = model.eval()
    return models


@torch.no_grad()
def score(models, op, split):
    rows, images = [], []
    ds = train.Step2MatDataset(DATA / f"test_{split}")
    for case in ds:
        case_id = Path(case["case_path"]).stem
        x = case["sino_blur"].unsqueeze(0).to(DEVICE)
        target = case["sino_clean"].unsqueeze(0).to(DEVICE)
        mu = case["mu"][0].numpy()
        inputs = {(0, "R"): x, (0, "C"): target}
        inputs.update({key: model(x) for key, model in models.items()})
        recon = {"mu": mu}
        for (seed, arm), sino in inputs.items():
            im = ev.tensor_to_array(op(sino))
            row = dict(split=split, case_id=case_id, seed=seed, arm=arm,
                       ssim=ev.calculate_ssim(im, mu), psnr=ev.calculate_psnr(im, mu),
                       sino_mse=float((sino - target).square().mean()), source_path=case["case_path"])
            assert np.isfinite([row[k] for k in METRICS]).all()
            rows.append(row)
            if seed in (0, SEEDS[0]):
                recon[arm] = im
        images.append(recon)
    return rows, images


def paired(rows, split, protocol):
    idx = {(r["case_id"], r["seed"], r["arm"]): r for r in rows}
    cases = sorted({r["case_id"] for r in rows})
    assert len(cases) == {"ID":100, "OOD":50}[split]
    assert len(idx) == len(rows) == len(cases) * (2 * len(SEEDS) + 2)
    diffs, averages, stats, means = [], [], [], []
    for arm in ("R", "A", "B", "C"):
        group = [r for r in rows if r["arm"] == arm]
        means.append(dict(split=split, arm=arm, n=len(cases),
                          **{k: float(np.mean([r[k] for r in group])) for k in METRICS}))
    for case in cases:
        by_seed = []
        for seed in SEEDS:
            d = {k: idx[case, seed, "B"][k] - idx[case, seed, "A"][k] for k in METRICS}
            diffs.append(dict(split=split, case_id=case, seed=seed, **d))
            by_seed.append(d)
        averages.append(dict(split=split, case_id=case,
                             **{k: np.mean([d[k] for d in by_seed]) for k in METRICS}))
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    resample = rng.integers(0, len(cases), size=(protocol["bootstrap_samples"], len(cases)))
    for metric in METRICS:
        for seed in (*SEEDS, "mean"):
            data = averages if seed == "mean" else [r for r in diffs if r["seed"] == seed]
            d = np.array([r[metric] for r in data])
            low, high = np.percentile(d[resample].mean(axis=1), [2.5, 97.5])
            gain = -d if metric == "sino_mse" else d
            stats.append(dict(split=split, metric=metric, seed=seed, n=len(d), mean=d.mean(),
                              median=np.median(d), sd=d.std(ddof=1), improved=int((gain>0).sum()),
                              worse=int((gain<0).sum()), ci_low=low, ci_high=high))
    return diffs, averages, stats, means


def plot_cases(out, split, averages, images):
    d = np.array([r["ssim"] for r in averages])
    choose = [d.argmin(), np.abs(d - np.median(d)).argmin(), d.argmax()]
    fig, axes = plt.subplots(3, 7, figsize=(15, 7.1), layout="constrained")
    titles = ["Phantom", "Direct", "Clean FBP", "A   beta 0", "B   beta 0.01", "|A - truth|", "|B - truth|"]
    for j, i in enumerate(choose):
        case_id = averages[i]["case_id"]
        record = images[i]
        fields = [record[k] for k in ("mu", "R", "C", "A", "B")]
        fields += [np.abs(record[k] - record["mu"]) for k in ("A", "B")]
        for col, (ax, im) in enumerate(zip(axes[j], fields)):
            ax.imshow(im, cmap="magma" if col >= 5 else "gray", vmin=0, vmax=1)
            ax.set(xticks=[], yticks=[])
            if not j:
                ax.set_title(titles[col])
        axes[j, 0].set_ylabel(f"{case_id}\n{d[i]:+.4f}")
    fig.suptitle(f"{split}   |   Selected by three-seed mean SSIM change   |   Images from seed {SEEDS[0]}")
    fig.savefig(out / f"{split}_cases.png", dpi=145)
    plt.close(fig)


def plot_training(out, histories):
    fig, axes = plt.subplots(3, 2, figsize=(10, 8.5), sharex=True, layout="constrained")
    for row, seed in enumerate(SEEDS):
        for col, field in enumerate(("data_loss", "physics_loss")):
            ax = axes[row, col]
            for arm, color in zip(ARMS, ["#275b92", "#c65426"]):
                for sample, style in [("train", "-"), ("val", "--")]:
                    values = [r[f"{sample}_{field}"] for r in histories[seed, arm]]
                    ax.plot(np.arange(1, EPOCHS+1), values, style, color=color, label=f"{arm} {sample}")
            if col == 0:
                ax.set_ylabel(f"Seed {seed}")
            if row == 0:
                ax.set_title(("Sinogram MSE", "Reconstruction MSE (unweighted)")[col])
            if row == 2:
                ax.set_xlabel("Epoch")
            ax.set_xticks([1, 5, 10, 15, 20])
            ax.set_yscale("log")
            ax.grid(alpha=0.2)
    axes[0, 0].legend(ncol=2, fontsize=9)
    fig.savefig(out / "training_curves.png", dpi=155)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--qc", type=Path, default=QC)
    p.add_argument("--runs", type=Path, default=RUNS)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    out = args.out or args.runs / "evaluation"
    train.set_seed(SEEDS[0])
    torch.set_num_threads(2)
    histories = check_runs(args.runs, args.qc)
    protocol = read(args.runs / "protocol.json")
    models = load_models(args.runs)
    op = train.DifferentiableFBP(geometry="aligned").to(DEVICE)
    out.mkdir(parents=True, exist_ok=False)
    plot_training(out, histories)
    records, pairs, by_case, stats, means = [], [], [], [], []
    for split in ("ID", "OOD"):
        rows, images = score(models, op, split)
        d, avg, summ, groups = paired(rows, split, protocol)
        plot_cases(out, split, avg, images)
        records.extend(rows)
        pairs.extend(d)
        by_case.extend(avg)
        stats.extend(summ)
        means.extend(groups)
        print(split, groups, [r for r in summ if r["seed"] == "mean"])
    assert len(records) == 1200 and len(pairs) == 450 and len(by_case) == 150
    table(out / "records.csv", records)
    table(out / "paired.csv", pairs)
    table(out / "case_mean_deltas.csv", by_case)
    table(out / "statistics.csv", stats)
    table(out / "group_means.csv", means)
    write_json(out / "evaluation.json", dict(
        script=digest(Path(__file__)), protocol=digest(args.runs / "protocol.json"),
        records=digest(out / "records.csv"), device=str(DEVICE), metric_direction="B minus A",
        criteria="higher SSIM and PSNR, lower sinogram MSE", figures_seed=SEEDS[0],
        plot_order=["minimum", "nearest median", "maximum"]))


if __name__ == "__main__":
    main()
