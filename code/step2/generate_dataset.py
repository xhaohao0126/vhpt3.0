#!/usr/bin/env python3
"""Generate fixed-split synthetic Step2 datasets and run a 5-case smoke overfit.

Each saved case contains:
    mu          ground-truth physical image, shape (image_size, image_size)
    sino_clean  clean Radon-like sinogram, shape (detector_count, angle_count)
    sino_blur   degraded / blurred sinogram, shape (detector_count, angle_count)

The generator is deterministic for a fixed seed and split configuration.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from scipy import ndimage


GLOBAL_SEED = 20260622
DEFAULT_IMAGE_SIZE = 128
DEFAULT_DETECTOR_COUNT = 200
DEFAULT_ANGLE_COUNT = 100
DEFAULT_SPLITS = {
    "train": 800,
    "val": 100,
    "test_ID": 100,
    "test_OOD": 50,
}


@dataclass(frozen=True)
class GeneratorConfig:
    seed: int = GLOBAL_SEED
    image_size: int = DEFAULT_IMAGE_SIZE
    detector_count: int = DEFAULT_DETECTOR_COUNT
    angle_count: int = DEFAULT_ANGLE_COUNT
    mu_background: float = 0.02
    mu_min: float = 0.0
    mu_max: float = 1.0
    gaussian_noise_range: tuple[float, float] = (0.002, 0.015)
    poisson_peak_range: tuple[float, float] = (2000.0, 20000.0)
    blur_sigma_detector_range: tuple[float, float] = (0.8, 2.5)
    blur_sigma_angle_range: tuple[float, float] = (0.2, 1.2)
    baseline_drift_range: tuple[float, float] = (0.0, 0.03)


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def case_seed(base_seed: int, split_name: str, case_index: int) -> int:
    split_offsets = {
        "train": 10_000,
        "val": 20_000,
        "test_ID": 30_000,
        "test_OOD": 40_000,
        "smoke": 50_000,
    }
    return int(base_seed + split_offsets.get(split_name, 90_000) + case_index)


def normalize01(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    mn = float(array.min())
    mx = float(array.max())
    if mx - mn < 1e-12:
        return np.zeros_like(array, dtype=np.float32)
    return ((array - mn) / (mx - mn)).astype(np.float32)


def draw_rotated_ellipse(canvas: np.ndarray, rng: np.random.Generator, extreme: bool = False) -> None:
    h, w = canvas.shape
    center = (int(rng.integers(w // 8, 7 * w // 8)), int(rng.integers(h // 8, 7 * h // 8)))
    if extreme:
        axes = (int(rng.integers(4, w // 3)), int(rng.integers(4, h // 2)))
    else:
        axes = (int(rng.integers(7, w // 4)), int(rng.integers(7, h // 4)))
    angle = float(rng.uniform(0, 180))
    value = float(rng.uniform(0.15, 1.0))
    cv2.ellipse(canvas, center, axes, angle, 0, 360, value, thickness=-1, lineType=cv2.LINE_AA)


def draw_polygon(canvas: np.ndarray, rng: np.random.Generator, extreme: bool = False) -> None:
    h, w = canvas.shape
    n_vertices = int(rng.integers(3, 9 if not extreme else 14))
    center = np.array([rng.uniform(w * 0.2, w * 0.8), rng.uniform(h * 0.2, h * 0.8)])
    base_radius = rng.uniform(w * 0.08, w * (0.22 if not extreme else 0.45))
    angles = np.sort(rng.uniform(0, 2 * np.pi, size=n_vertices))
    radii = base_radius * rng.uniform(0.35 if extreme else 0.65, 1.45 if extreme else 1.15, size=n_vertices)
    points = np.stack([center[0] + radii * np.cos(angles), center[1] + radii * np.sin(angles)], axis=1)
    points = np.clip(points, 0, w - 1).astype(np.int32)
    value = float(rng.uniform(0.12, 1.0))
    cv2.fillPoly(canvas, [points], value, lineType=cv2.LINE_AA)


def draw_ring(canvas: np.ndarray, rng: np.random.Generator, extreme: bool = False) -> None:
    h, w = canvas.shape
    center = (int(rng.integers(w // 5, 4 * w // 5)), int(rng.integers(h // 5, 4 * h // 5)))
    outer = int(rng.integers(w // 10, w // 3 if extreme else w // 5))
    inner = max(2, int(outer * rng.uniform(0.35, 0.75)))
    value = float(rng.uniform(0.35, 1.0))
    cv2.circle(canvas, center, outer, value, thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, center, inner, 0.0, thickness=-1, lineType=cv2.LINE_AA)


def draw_blob(canvas: np.ndarray, rng: np.random.Generator, extreme: bool = False) -> None:
    h, w = canvas.shape
    noise = rng.normal(0, 1, size=(h, w)).astype(np.float32)
    sigma = float(rng.uniform(3.0, 10.0 if not extreme else 18.0))
    smooth = ndimage.gaussian_filter(noise, sigma=sigma)
    threshold = float(np.quantile(smooth, 0.72 if not extreme else 0.55))
    blob = smooth > threshold
    value = float(rng.uniform(0.12, 0.8))
    canvas[blob] = np.maximum(canvas[blob], value)


def generate_phantom(
    rng: np.random.Generator,
    image_size: int = DEFAULT_IMAGE_SIZE,
    ood: bool = False,
    public_image: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, dict]:
    """Generate one physical ground-truth image mu.

    The function extends a simple ellipse generator with polygons, rings,
    random blobs, intersections, and optional external public-image shapes.
    """
    if public_image is not None:
        resized = cv2.resize(public_image.astype(np.float32), (image_size, image_size), interpolation=cv2.INTER_AREA)
        mu = normalize01(resized)
        mu = 0.02 + 0.95 * mu
        return mu.astype(np.float32), {"phantom_type": "public_shape", "num_objects": None}

    canvas = np.full((image_size, image_size), 0.02, dtype=np.float32)
    num_objects = int(rng.integers(5, 14 if not ood else 24))
    shape_choices = ["ellipse", "polygon", "ring", "blob"] if not ood else ["polygon", "ring", "blob"]

    for _ in range(num_objects):
        shape = str(rng.choice(shape_choices))
        if shape == "ellipse":
            draw_rotated_ellipse(canvas, rng, extreme=ood)
        elif shape == "polygon":
            draw_polygon(canvas, rng, extreme=ood)
        elif shape == "ring":
            draw_ring(canvas, rng, extreme=ood)
        else:
            draw_blob(canvas, rng, extreme=ood)

        # Random intersections/subtractions create harder non-convex geometry.
        if rng.random() < (0.25 if not ood else 0.55):
            mask = np.zeros_like(canvas)
            draw_rotated_ellipse(mask, rng, extreme=True)
            if rng.random() < 0.5:
                canvas[mask > 0.05] = np.maximum(canvas[mask > 0.05], mask[mask > 0.05])
            else:
                canvas[mask > 0.05] *= float(rng.uniform(0.0, 0.35))

    canvas = ndimage.gaussian_filter(canvas, sigma=float(rng.uniform(0.15, 0.7)))
    canvas = normalize01(canvas)
    canvas = np.clip(canvas, 0.0, 1.0).astype(np.float32)
    return canvas, {"phantom_type": "synthetic_ood" if ood else "synthetic_id", "num_objects": num_objects}


def radon_like_transform(mu: np.ndarray, angle_count: int, detector_count: int) -> np.ndarray:
    """Simple deterministic Radon-like projection using rotation and summation."""
    angles = np.linspace(0.0, 180.0, angle_count, endpoint=False)
    projections = []
    for angle in angles:
        rotated = ndimage.rotate(mu, angle, reshape=False, order=1, mode="constant", cval=0.0, prefilter=False)
        projection = rotated.sum(axis=0).astype(np.float32)
        projection = cv2.resize(projection[:, None], (1, detector_count), interpolation=cv2.INTER_CUBIC).ravel()
        projections.append(projection)
    sino = np.stack(projections, axis=1).astype(np.float32)
    return normalize01(sino)


def apply_blur_and_noise(sino_clean: np.ndarray, rng: np.random.Generator, cfg: GeneratorConfig, ood: bool = False) -> tuple[np.ndarray, dict]:
    sigma_detector = float(rng.uniform(*cfg.blur_sigma_detector_range)) * (1.8 if ood else 1.0)
    sigma_angle = float(rng.uniform(*cfg.blur_sigma_angle_range)) * (1.8 if ood else 1.0)
    sino = ndimage.gaussian_filter(sino_clean, sigma=(sigma_detector, sigma_angle)).astype(np.float32)

    # Low-frequency baseline drift along detector and angle axes.
    drift_strength = float(rng.uniform(*cfg.baseline_drift_range)) * (2.0 if ood else 1.0)
    if drift_strength > 0:
        detector_axis = np.linspace(0, 2 * np.pi, sino.shape[0], dtype=np.float32)[:, None]
        angle_axis = np.linspace(0, 2 * np.pi, sino.shape[1], dtype=np.float32)[None, :]
        drift = drift_strength * (np.sin(detector_axis * rng.uniform(0.5, 2.0)) + np.cos(angle_axis * rng.uniform(0.5, 2.0)))
        sino = sino + drift.astype(np.float32)

    # Poisson-like degradation in a normalized intensity domain.
    peak = float(rng.uniform(*cfg.poisson_peak_range)) / (4.0 if ood else 1.0)
    scaled = np.clip(normalize01(sino), 0.0, 1.0) * peak
    sino = (rng.poisson(scaled).astype(np.float32) / max(peak, 1.0)).astype(np.float32)

    gaussian_std = float(rng.uniform(*cfg.gaussian_noise_range)) * (2.5 if ood else 1.0)
    sino = sino + rng.normal(0.0, gaussian_std, size=sino.shape).astype(np.float32)
    sino = normalize01(sino)

    meta = {
        "blur_sigma_detector": sigma_detector,
        "blur_sigma_angle": sigma_angle,
        "baseline_drift_strength": drift_strength,
        "poisson_peak": peak,
        "gaussian_noise_std": gaussian_std,
    }
    return sino.astype(np.float32), meta


def load_public_images(public_dir: Optional[Path]) -> list[np.ndarray]:
    if public_dir is None or not public_dir.exists():
        return []
    images: list[np.ndarray] = []
    for path in sorted(public_dir.glob("**/*")):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
            continue
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is not None:
            images.append(normalize01(image))
    return images


def save_case(path: Path, mu: np.ndarray, sino_clean: np.ndarray, sino_blur: np.ndarray, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    scipy.io.savemat(
        path,
        {
            "mu": mu.astype(np.float32),
            "sino_clean": sino_clean.astype(np.float32),
            "sino_blur": sino_blur.astype(np.float32),
            "meta_json": json.dumps(meta, sort_keys=True),
        },
    )


def generate_case(split_name: str, case_index: int, cfg: GeneratorConfig, public_images: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    seed = case_seed(cfg.seed, split_name, case_index)
    rng = np.random.default_rng(seed)
    is_ood = split_name == "test_OOD"
    public_image = None
    source = "procedural"
    if is_ood and public_images and rng.random() < 0.5:
        public_image = public_images[int(rng.integers(0, len(public_images)))]
        source = "public_shape"

    mu, phantom_meta = generate_phantom(rng, cfg.image_size, ood=is_ood, public_image=public_image)
    sino_clean = radon_like_transform(mu, cfg.angle_count, cfg.detector_count)
    sino_blur, degradation_meta = apply_blur_and_noise(sino_clean, rng, cfg, ood=is_ood)
    meta = {
        "case_index": case_index,
        "split": split_name,
        "seed": seed,
        "source": source,
        "config": asdict(cfg),
        "phantom": phantom_meta,
        "degradation": degradation_meta,
    }
    return mu, sino_clean, sino_blur, meta


def generate_dataset(output_dir: Path, cfg: GeneratorConfig, public_dir: Optional[Path], split_counts: dict[str, int]) -> None:
    set_global_seed(cfg.seed)
    public_images = load_public_images(public_dir)
    manifest = {"config": asdict(cfg), "splits": {}, "public_images_loaded": len(public_images)}

    for split_name, count in split_counts.items():
        manifest["splits"][split_name] = []
        for case_index in range(1, count + 1):
            mu, sino_clean, sino_blur, meta = generate_case(split_name, case_index, cfg, public_images)
            case_name = f"case_{case_index:03d}"
            relative_path = Path(split_name) / case_name / f"{case_name}.mat"
            save_case(output_dir / relative_path, mu, sino_clean, sino_blur, meta)
            manifest["splits"][split_name].append(str(relative_path).replace("\\", "/"))
        print(f"Generated {count:4d} cases for {split_name} -> {output_dir / split_name}")

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def load_cases(split_dir: Path, limit: Optional[int] = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    paths = sorted(split_dir.glob("case_*/*.mat"))
    if limit is not None:
        paths = paths[:limit]
    if not paths:
        raise FileNotFoundError(f"No .mat cases found under {split_dir}")
    mus, clean, blur = [], [], []
    for path in paths:
        data = scipy.io.loadmat(path)
        mus.append(data["mu"].astype(np.float32))
        clean.append(data["sino_clean"].astype(np.float32))
        blur.append(data["sino_blur"].astype(np.float32))
    return np.stack(mus), np.stack(clean), np.stack(blur)


def run_smoke_overfit(output_dir: Path, public_dir: Optional[Path], cfg: GeneratorConfig, epochs: int = 250) -> None:
    """Generate 5 samples, overfit a tiny CNN, calculate loss, and save figures."""
    smoke_dir = output_dir / "smoke_5"
    generate_dataset(smoke_dir, cfg, public_dir, {"smoke": 5})
    _, y_clean, x_blur = load_cases(smoke_dir / "smoke")
    x = x_blur[..., None].astype(np.float32)
    y = y_clean[..., None].astype(np.float32)

    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("TensorFlow is required for --smoke-overfit") from exc

    tf.keras.utils.set_random_seed(cfg.seed)
    model = models.Sequential(
        [
            layers.Input(shape=x.shape[1:]),
            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.Conv2D(1, 1, padding="same", activation="sigmoid"),
        ],
        name="smoke_overfit_cnn",
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=3e-3), loss="mse", metrics=["mae"])
    history = model.fit(x, y, batch_size=5, epochs=epochs, verbose=0, shuffle=False)
    pred = model.predict(x, verbose=0)
    mse = float(np.mean((pred - y) ** 2))
    mae = float(np.mean(np.abs(pred - y)))

    result_dir = smoke_dir / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    model.save(result_dir / "smoke_overfit.keras")
    with (result_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump({"mse": mse, "mae": mae, "epochs": epochs, "loss_history": [float(v) for v in history.history["loss"]]}, f, indent=2)

    fig, axes = plt.subplots(5, 3, figsize=(9, 13))
    for i in range(5):
        axes[i, 0].imshow(x[i, ..., 0], cmap="gray")
        axes[i, 0].set_title(f"case {i + 1}: blur")
        axes[i, 1].imshow(pred[i, ..., 0], cmap="gray")
        axes[i, 1].set_title("prediction")
        axes[i, 2].imshow(y[i, ..., 0], cmap="gray")
        axes[i, 2].set_title("clean target")
        for j in range(3):
            axes[i, j].axis("off")
    fig.tight_layout()
    fig.savefig(result_dir / "comparison_figure.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history.history["loss"], label="train MSE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(result_dir / "loss_curve.png", dpi=180)
    plt.close(fig)

    threshold = 2e-3
    print(f"Smoke overfit complete: MSE={mse:.8f}, MAE={mae:.8f}, threshold={threshold}")
    if not math.isfinite(mse) or mse > threshold:
        raise RuntimeError(f"Smoke overfit did not reach the required loss threshold: MSE={mse:.8f}")


def parse_split_counts(raw: str) -> dict[str, int]:
    if not raw:
        return dict(DEFAULT_SPLITS)
    counts = dict(DEFAULT_SPLITS)
    for item in raw.split(","):
        key, value = item.split("=", 1)
        counts[key.strip()] = int(value)
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate fixed-split Step2 synthetic dataset")
    parser.add_argument("--output-dir", default="output/phase1_dataset", type=Path)
    parser.add_argument("--public-dir", default=None, type=Path, help="Optional folder containing public dataset images for OOD shapes")
    parser.add_argument("--seed", default=GLOBAL_SEED, type=int)
    parser.add_argument("--image-size", default=DEFAULT_IMAGE_SIZE, type=int)
    parser.add_argument("--detector-count", default=DEFAULT_DETECTOR_COUNT, type=int)
    parser.add_argument("--angle-count", default=DEFAULT_ANGLE_COUNT, type=int)
    parser.add_argument("--split-counts", default="", help="Override counts, e.g. train=10,val=2,test_ID=2,test_OOD=1")
    parser.add_argument("--smoke-overfit", action="store_true", help="Generate 5 samples and run overfit/evaluation before full generation")
    parser.add_argument("--smoke-epochs", default=250, type=int)
    parser.add_argument("--skip-full", action="store_true", help="Only run smoke flow")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = GeneratorConfig(
        seed=args.seed,
        image_size=args.image_size,
        detector_count=args.detector_count,
        angle_count=args.angle_count,
    )
    set_global_seed(cfg.seed)

    if args.smoke_overfit:
        run_smoke_overfit(args.output_dir, args.public_dir, cfg, epochs=args.smoke_epochs)

    if not args.skip_full:
        generate_dataset(args.output_dir, cfg, args.public_dir, parse_split_counts(args.split_counts))


if __name__ == "__main__":
    main()
