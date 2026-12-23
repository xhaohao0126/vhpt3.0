"""Validation-only extension of the frozen first A/B pair."""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from calibrate_fbp import DATA, DEVICE, QC, RUNS, digest, ev, sources, train, write_json
from evaluate_paired import read
from train_paired import BATCH, EPOCHS, SEEDS, batches, cache, state_hash

SEED = SEEDS[0]
OUT = RUNS.parent / "sensitivity_v1"
PLANS = {"A": (0., "mse"), "B": (.01, "mse"), "M05": (.05, "mse"),
         "M10": (.1, "mse"), "M50": (.5, "mse"),
         "S": (.01, "ssim"), "MS": (.01, "mse_ssim")}


def location(root, arm):
    return (RUNS if arm in ("A", "B") else root) / f"{arm}_{SEED}"


def verify_inputs():
    audit = read(QC / "audit.json")
    assert audit["sources"] == sources()
    assert audit["manifest"] == digest(DATA / "manifest.json")
    assert audit["cases"] == digest(QC / "cases.csv")
    with (QC / "cases.csv").open() as f:
        for row in csv.DictReader(f):
            if row["split"] in ("train", "val"):
                assert digest(Path(row["path"])) == row["sha256"]
    protocol = read(RUNS / "protocol.json")
    assert protocol["script"] == digest(Path(__file__).with_name("train_paired.py"))
    assert protocol["qc"] == digest(QC / "audit.json")
    schedule = RUNS / f"order_{SEED}.npy"
    ref = read(location(OUT, "A") / "config.json")
    assert ref["order_sha256"] == digest(schedule)
    order = np.load(schedule)
    np.testing.assert_array_equal(np.sort(order), np.tile(np.arange(800), (EPOCHS, 1)))
    return ref, torch.from_numpy(order).to(DEVICE)


def verified_model(root, name, ref):
    folder = location(root, name)
    cfg = read(folder / "config.json")
    beta, metric = PLANS[name]
    assert cfg == dict(ref, arm=name, beta=beta, physics_loss=metric)
    done = read(folder / "completed.json")
    assert done["epochs"] == EPOCHS and done["updates"] == 4000 and done["reload_equal"]
    assert done["sha256"] == digest(folder / "last_model.pt")
    net = ev.Step2TinyUNet(base_channels=16).to(DEVICE).eval()
    net.load_state_dict(ev.load_state_dict(folder / "last_model.pt", DEVICE), strict=True)
    return net


def fit(folder, cfg, order, training, val):
    train.set_seed(SEED)
    net = train.Step2UNet(base_channels=cfg["base_channels"]).to(DEVICE)
    assert state_hash(net) == cfg["initial_sha256"]
    criterion = train.CompositePhysicsLoss(alpha=1, beta=cfg["beta"], geometry="aligned",
                                           physics_metric=cfg["physics_loss"]).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    ids = torch.arange(len(val["mu"]), device=DEVICE)
    folder.mkdir()
    write_json(folder / "config.json", cfg)
    history = []
    for epoch, indices in enumerate(order, 1):
        t = time.monotonic()
        tr = train.run_epoch(net, batches(training, indices), criterion, DEVICE, opt)
        va = train.run_epoch(net, batches(val, ids), criterion, DEVICE)
        rec = dict(epoch=epoch, seconds=time.monotonic()-t)
        for name, metrics in (("train", tr), ("val", va)):
            assert np.isfinite(list(metrics.values())).all()
            rec.update({f"{name}_{k}": v for k, v in metrics.items()})
            rec[f"{name}_weighted_ratio"] = cfg["beta"] * metrics["physics_loss"] / metrics["data_loss"]
        history.append(rec)
        write_json(folder / "training_log.json", dict(config=cfg, history=history))
        print(folder.name, epoch, round(rec["seconds"], 2), va["sino_mse"])
    path = folder / "last_model.pt"
    torch.save(net.state_dict(), path)
    clone = ev.Step2TinyUNet(base_channels=16).to(DEVICE).eval()
    clone.load_state_dict(ev.load_state_dict(path, DEVICE), strict=True)
    with torch.no_grad():
        x = val["sino_blur"][:BATCH]
        torch.testing.assert_close(net.eval()(x), clone(x), atol=0, rtol=0)
    write_json(folder / "completed.json", dict(epochs=EPOCHS, sha256=digest(path),
               updates=order.numel()//BATCH, reload_equal=True))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    root = p.parse_args().out
    torch.set_num_threads(2)
    ref, order = verify_inputs()
    assert ref["geometry"] == "aligned" and ref["batch_size"] == BATCH
    protocol = dict(plans={k:list(v) for k,v in PLANS.items()}, seed=SEED,
                    script=digest(Path(__file__)), parent=digest(RUNS / "protocol.json"),
                    reused=["A", "B"], primary="mean validation reconstruction SSIM",
                    secondary=["PSNR", "sinogram MSE", "weighted parameter gradients"],
                    weights="epoch 20", mixed="MSE + 0.1*(1-SSIM)", selection="validation only")
    if root.exists():
        assert read(root / "protocol.json") == protocol
    else:
        root.mkdir()
        write_json(root / "protocol.json", protocol)
    training, val = cache("train"), cache("val")
    for name, (beta, metric) in PLANS.items():
        folder = location(root, name)
        if name not in ("A", "B") and not folder.exists():
            fit(folder, dict(ref, arm=name, beta=beta, physics_loss=metric), order, training, val)
        verified_model(root, name, ref)
        print("Matched", name)


if __name__ == "__main__":
    main()
