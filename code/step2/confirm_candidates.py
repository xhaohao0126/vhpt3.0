"""Extend the archived single-seed sensitivity run with two matched seeds."""
import numpy as np
import torch
import train_sensitivity as sweep
from train_sensitivity import OUT, RUNS, SEEDS, PLANS, cache, read, digest, DEVICE, write_json

ROOT = RUNS.parent / "confirmation_v1"
ARMS = ("A","B","M50","S")


def folder(seed, arm):
    base = RUNS if arm in ("A","B") else OUT if seed == SEEDS[0] else ROOT
    return base / f"{arm}_{seed}"


def models(do_train=False):
    torch.set_num_threads(2)
    assert read(OUT / "protocol.json")["script"] == digest(sweep.Path(sweep.__file__))
    sweep.verify_inputs()
    nets, records = {}, []
    if do_train:
        data = cache("train"), cache("val")
    for seed in SEEDS:
        # The archived training helpers derive both paths and initialization from SEED.
        sweep.SEED = seed
        ref = read(folder(seed, "A") / "config.json")
        path = RUNS / f"order_{seed}.npy"
        assert ref["seed"] == seed and ref["order_sha256"] == digest(path)
        order = np.load(path)
        np.testing.assert_array_equal(np.sort(order), np.tile(np.arange(800), (20,1)))
        for arm in ARMS:
            loc = folder(seed, arm)
            if do_train and seed != SEEDS[0] and arm in ("M50","S") and not loc.exists():
                beta, metric = PLANS[arm]
                cfg = dict(ref, arm=arm, beta=beta, physics_loss=metric)
                sweep.fit(loc, cfg, torch.from_numpy(order).to(DEVICE), *data)
            nets[seed,arm] = sweep.verified_model(loc.parent, arm, ref)
            log = read(loc / "training_log.json")
            assert len(log["history"]) == 20 and log["config"] == read(loc / "config.json")
            records.append(dict(path=loc.as_posix(), completed=read(loc / "completed.json"),
                                config=read(loc / "config.json")))
            print("Verified", seed, arm)
    sweep.SEED = SEEDS[0]
    if do_train:
        write_json(ROOT / "weights.json", records)
    else:
        assert records == read(ROOT / "weights.json")
    return nets


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    models(True)
