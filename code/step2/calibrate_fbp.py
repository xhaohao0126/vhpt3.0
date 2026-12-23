"""Freeze the synthetic acquisition geometry and audit the fixed Phase 1 cases."""
import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy import ndimage
import torch

import evaluate_model as ev
import train_step2 as train
from generate_dataset import radon_like_transform

DATA = Path("output/phase1_dataset")
QC = Path("experiments/qc/thesis_v1")
RUNS = Path("experiments/results/thesis_v1")
GEOMETRIES = ("legacy", "angles_only", "aligned")
SPLITS = {"train": 800, "val": 100, "test_ID": 100, "test_OOD": 50}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sources():
    return {str(path.as_posix()): digest(path) for path in [
        Path("code/physics/torch_fbp_loss.py"),
        *(Path("code/step2") / (name + ".py") for name in
          ("calibrate_fbp", "generate_dataset", "train_step2", "evaluate_model", "train_step2_torch"))
    ]}


def audit(folder):
    manifest = json.loads((DATA / "manifest.json").read_text())
    seen, rows = {}, []
    shapes = {"sino_clean": (200, 100), "sino_blur": (200, 100), "mu": (128, 128)}
    for split, count in SPLITS.items():
        cases = train.Step2MatDataset(DATA / split, normalize=False)
        paths = [p.relative_to(DATA).as_posix() for p in cases.case_paths]
        assert len(paths) == count and paths == manifest["splits"][split], split
        for item in cases:
            path = Path(item["case_path"])
            row = dict(split=split, path=path.as_posix(), sha256=digest(path))
            for key, shape in shapes.items():
                a = item[key][0].numpy()
                low, high = float(a.min()), float(a.max())
                assert a.shape == shape and np.isfinite(a).all() and -1e-6 <= low < high <= 1.000001, path
                row[key + "_min"], row[key + "_max"] = low, high
            fingerprint = hashlib.sha256(item["mu"].numpy().tobytes()).hexdigest()
            assert fingerprint not in seen, (path, seen.get(fingerprint))
            seen[fingerprint] = path
            row["mu_sha256"] = fingerprint
            rows.append(row)
        print(split, count, "OK")
    table(folder / "cases.csv", rows)
    return len(seen)


def centroid(image):
    # Half-maximum support suppresses the FBP background offset.
    return np.array(ndimage.center_of_mass(image >= 0.5))


def phantom_set():
    y, x = np.indices((128, 128))
    def disk(row, col, radius):
        return ((y - row)**2 + (x - col)**2 <= radius**2).astype(np.float32)
    return {"center": disk(63.5, 63.5, 16), "offset": disk(37, 88, 7),
            "double": disk(38, 45, 10) + 0.8 * disk(84, 96, 6)}


def check_targets(folder, ops):
    rows = []
    fig, axes = plt.subplots(3, 5, figsize=(12, 7), layout="constrained")
    for line, (name, ref) in enumerate(phantom_set().items()):
        sino = ev.to_model_tensor(radon_like_transform(ref, 100, 200), DEVICE)
        images = {"Reference": ref}
        for mode, op in ops.items():
            img = ev.tensor_to_array(op(sino))
            images[mode] = img
            shift = centroid(img) - centroid(ref)
            # Match disconnected targets by area to detect reflections and rotations.
            def centers(a):
                labels, count = ndimage.label(a >= 0.5)
                groups = sorted(range(1, count+1), key=lambda j: -(labels == j).sum())
                return np.array([ndimage.center_of_mass(labels == j) for j in groups])
            truth = centers(ref)
            found = centers(img)[:len(truth)]
            assert truth.shape == found.shape
            error = np.linalg.norm(found - truth, axis=1).max()
            rows.append(dict(target=name, geometry=mode, dy=shift[0], dx=shift[1],
                             max_component_error=error, ssim=ev.calculate_ssim(img, ref)))
            if mode == "aligned":
                assert error < 1.0, (name, error)
        images["Absolute error"] = np.abs(images["aligned"] - ref)
        for ax, (title, im) in zip(axes[line], images.items()):
            ax.imshow(im, cmap="magma" if title == "Absolute error" else "gray", vmin=0, vmax=1)
            ax.set(xticks=[], yticks=[])
            if line == 0:
                ax.set_title(title.replace("_", " ").capitalize())
        axes[line, 0].set_ylabel(name.title())
    table(folder / "targets.csv", rows)
    fig.savefig(folder / "geometry.png", dpi=150)
    plt.close(fig)
    print("Targets", rows)


def check_training(ops):
    val = train.Step2MatDataset(DATA / "val")
    batch = torch.stack([val[i]["sino_blur"] for i in range(4)]).to(DEVICE).requires_grad_()
    ref = torch.stack([val[i]["mu"] for i in range(4)]).to(DEVICE)
    pred = ops["aligned"](batch)
    grad, = torch.autograd.grad((pred - ref).square().mean(), batch)
    assert torch.isfinite(grad).all() and grad.norm() > 0
    m = train.Step2UNet().eval()
    clone = ev.Step2TinyUNet(base_channels=16).eval()
    clone.load_state_dict(m.state_dict(), strict=True)
    raw = scipy.io.loadmat(val.case_paths[0])
    np.testing.assert_allclose(radon_like_transform(raw["mu"], 100, 200), raw["sino_clean"], atol=1e-5)
    with torch.no_grad():
        x = val[0]["sino_blur"].unsqueeze(0)
        for label in (None, raw["sino_clean"], raw["sino_clean"] * 10 - 5):
            test = ev.to_model_tensor(ev.normalize_like_training(raw["sino_blur"], label), "cpu")
            assert torch.equal(test, x) and torch.equal(m(x), clone(test))
    return float(grad.norm())


@torch.no_grad()
def validate(folder, ops):
    rows = []
    fig, axes = plt.subplots(2, 5, figsize=(12, 5), layout="constrained")
    for i, item in enumerate(train.Step2MatDataset(DATA / "val")):
        ref = item["mu"][0].numpy()
        for j, key in enumerate(("sino_clean", "sino_blur")):
            inp = item[key].unsqueeze(0).to(DEVICE)
            images = {"Reference": ref}
            for mode, op in ops.items():
                img = ev.tensor_to_array(op(inp))
                images[mode] = img
                shift = centroid(img) - centroid(ref)
                rows.append(dict(case=Path(item["case_path"]).stem, input=key, geometry=mode,
                                 psnr=ev.calculate_psnr(img, ref), ssim=ev.calculate_ssim(img, ref),
                                 dy=shift[0], dx=shift[1], centroid_px=np.linalg.norm(shift)))
            if i == 0:
                images["Absolute error"] = np.abs(images["aligned"] - ref)
                for ax, (title, im) in zip(axes[j], images.items()):
                    ax.imshow(im, cmap="magma" if title == "Absolute error" else "gray", vmin=0, vmax=1)
                    ax.set(xticks=[], yticks=[])
                    if not j:
                        ax.set_title(title.replace("_", " ").capitalize())
                axes[j, 0].set_ylabel(key)
    fig.savefig(folder / "val_001.png", dpi=150)
    plt.close(fig)
    assert len(rows) == 600
    table(folder / "validation.csv", rows)
    means = []
    for mode in ops:
        for key in ("sino_clean", "sino_blur"):
            group = [r for r in rows if r["geometry"] == mode and r["input"] == key]
            means.append(dict(geometry=mode, input=key, n=len(group),
                              **{k: float(np.mean([r[k] for r in group]))
                                 for k in ("psnr", "ssim", "centroid_px", "dy", "dx")}))
    return means


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=QC)
    folder = parser.parse_args().out
    folder.mkdir(parents=True, exist_ok=False)
    train.set_seed(20260622)
    torch.set_num_threads(2)
    unique = audit(folder)
    ops = {mode: train.DifferentiableFBP(geometry=mode).to(DEVICE) for mode in GEOMETRIES}
    np.testing.assert_allclose(ops["aligned"].angles.cpu().numpy(),
                               np.arange(100) * np.pi / 100, atol=4e-7)
    check_targets(folder, ops)
    grad = check_training(ops)
    summary = validate(folder, ops)
    print(summary, "gradient norm", grad)
    write_json(folder / "audit.json", dict(
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        python=sys.version, platform=platform.platform(), torch=torch.__version__,
        cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), scipy=scipy.__version__,
        cv2=cv2.__version__, numpy=np.__version__, matplotlib=matplotlib.__version__,
        device=torch.cuda.get_device_name() if DEVICE.type == "cuda" else "CPU",
        manifest=digest(DATA / "manifest.json"), cases=digest(folder / "cases.csv"), unique_mu=unique,
        sources=sources(), label_independent=True, strict_load=True, gradient_norm=grad,
        half_max_centroid=True, validation=summary))


if __name__ == "__main__":
    main()
