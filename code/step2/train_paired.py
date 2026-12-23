"""Run matched A/B training using the same epoch loop and validation set."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from calibrate_fbp import DATA, DEVICE, QC, RUNS, digest, ev, sources, train, write_json

SEEDS = (20260622, 20260623, 20260624)
ARMS = {"A": 0.0, "B": 0.01}
EPOCHS = 20
BATCH = 4


def check_data(qc):
    audit = json.loads((qc / "audit.json").read_text())
    assert audit["sources"] == sources() and audit["unique_mu"] == 1050
    assert digest(DATA / "manifest.json") == audit["manifest"]
    assert digest(qc / "cases.csv") == audit["cases"]
    with (qc / "cases.csv").open() as f:
        for row in csv.DictReader(f):
            assert digest(Path(row["path"])) == row["sha256"], row["path"]


def cache(split):
    ds = train.Step2MatDataset(DATA / split)
    cases = next(iter(DataLoader(ds, batch_size=len(ds))))
    return {k: cases[k].to(DEVICE) for k in ("mu", "sino_clean", "sino_blur")}


def batches(data, order):
    for idx in order.split(BATCH):
        yield {k: t.index_select(0, idx) for k, t in data.items()}


def state_hash(net):
    h = hashlib.sha256()
    for k, t in net.state_dict().items():
        h.update(k.encode())
        h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def fit(out, arm, seed, train_data, val_data, order):
    folder = out / f"{arm}_{seed}"
    folder.mkdir()
    train.set_seed(seed)
    model = train.Step2UNet(base_channels=16).to(DEVICE)
    beta = ARMS[arm]
    cfg = dict(arm=arm, seed=seed, beta=beta, alpha=1, optimizer="AdamW", lr=0.001,
               weight_decay=0.0, batch_size=BATCH, epochs=EPOCHS, base_channels=16,
               data_loss="mse", physics_loss="mse", geometry="aligned",
               initial_sha256=state_hash(model), order_sha256=digest(out / f"order_{seed}.npy"),
               device=str(DEVICE), normalization="per-array minmax", dtype="float32")
    write_json(folder / "config.json", cfg)
    criterion = train.CompositePhysicsLoss(alpha=1, beta=beta, geometry=cfg["geometry"]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.0)
    val_order = torch.arange(len(val_data["mu"]), device=DEVICE)
    history = []
    for epoch, indices in enumerate(order, 1):
        start = time.monotonic()
        tr = train.run_epoch(model, batches(train_data, indices), criterion, DEVICE, optimizer)
        val = train.run_epoch(model, batches(val_data, val_order), criterion, DEVICE)
        rec = dict(epoch=epoch, seconds=time.monotonic() - start)
        for name, metrics in [("train", tr), ("val", val)]:
            assert np.isfinite(list(metrics.values())).all()
            rec.update({f"{name}_{k}": v for k, v in metrics.items()})
            rec[f"{name}_weighted_ratio"] = beta * metrics["physics_loss"] / metrics["data_loss"]
        history.append(rec)
        write_json(folder / "training_log.json", dict(config=cfg, history=history))
        print(folder.name, epoch, f"{rec['seconds']:.2f}s", "val MSE", val["sino_mse"])
    weights = folder / "last_model.pt"
    torch.save(model.state_dict(), weights)
    reload_model = ev.Step2TinyUNet(base_channels=16).to(DEVICE).eval()
    reload_model.load_state_dict(ev.load_state_dict(weights, DEVICE), strict=True)
    with torch.no_grad():
        x = val_data["sino_blur"][:BATCH]
        torch.testing.assert_close(model.eval()(x), reload_model(x), rtol=0, atol=0)
    write_json(folder / "completed.json", dict(sha256=digest(weights), epochs=len(history),
                                               updates=len(history)*len(order[0])//BATCH, reload_equal=True))
    return cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--qc", type=Path, default=QC)
    p.add_argument("--out", type=Path, default=RUNS)
    args = p.parse_args()
    torch.set_num_threads(2)
    check_data(args.qc)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "protocol.json", dict(qc=digest(args.qc / "audit.json"),
               script=digest(Path(__file__)), primary="ID mean paired B - A FBP SSIM",
               secondary=["OOD SSIM", "PSNR", "sinogram MSE"], seeds=SEEDS, arms=ARMS,
               weights="last_model.pt", bootstrap_samples=10000, bootstrap_unit="case averaged over seeds",
               bootstrap_seed=20260622, evaluation_data="historical test_ID and test_OOD"))
    train_data, val_data = cache("train"), cache("val")
    for seed in SEEDS:
        g = torch.Generator().manual_seed(seed)
        order = torch.stack([torch.randperm(len(train_data["mu"]), generator=g) for _ in range(EPOCHS)])
        np.save(args.out / f"order_{seed}.npy", order.numpy())
        schedule = order.to(DEVICE)
        a, b = [fit(args.out, arm, seed, train_data, val_data, schedule) for arm in ARMS]
        assert all(a[k] == b[k] for k in a if k not in ("arm", "beta"))
        print("Matched pair verified", seed)


if __name__ == "__main__":
    main()
