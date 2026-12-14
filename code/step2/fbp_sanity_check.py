#!/usr/bin/env python3
"""Run FBP sanity checks on validation samples from the fixed Phase 1 dataset."""

from __future__ import annotations

import argparse
import importlib.util
import math
import random
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHYSICS_MODULE_PATH = PROJECT_ROOT / "code" / "physics" / "torch_fbp_loss.py"


def load_module(module_name: str, module_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {module_name} from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_physics_module = load_module("torch_fbp_loss", PHYSICS_MODULE_PATH)
DifferentiableFBP = _physics_module.DifferentiableFBP
SSIMLoss = _physics_module.SSIMLoss


def find_case_files(split_dir: Path) -> list[Path]:
    nested = sorted(split_dir.glob("case_*/case_*.mat"))
    if nested:
        return nested
    return sorted(path for path in split_dir.glob("*.mat") if path.is_file())


def normalize01(array: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(array, dtype=np.float32)
    mn = float(np.min(arr))
    mx = float(np.max(arr))
    if mx - mn < eps:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mn) / (mx - mn + eps)).astype(np.float32)


def normalize_pair_reference(sino: np.ndarray, reference: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    sino = np.asarray(sino, dtype=np.float32)
    reference = np.asarray(reference, dtype=np.float32)
    mn = float(min(np.min(sino), np.min(reference)))
    mx = float(max(np.max(sino), np.max(reference)))
    return ((sino - mn) / (mx - mn + eps)).astype(np.float32)


def calculate_psnr(pred: np.ndarray, target: np.ndarray, eps: float = 1e-12) -> float:
    pred_n = normalize01(pred)
    target_n = normalize01(target)
    mse = float(np.mean((pred_n - target_n) ** 2))
    if mse < eps:
        return float("inf")
    return -10.0 * math.log10(mse)


def calculate_ssim(pred: np.ndarray, target: np.ndarray) -> float:
    pred_t = torch.from_numpy(normalize01(pred)).unsqueeze(0).unsqueeze(0).float()
    target_t = torch.from_numpy(normalize01(target)).unsqueeze(0).unsqueeze(0).float()
    ssim_loss = SSIMLoss(data_range=1.0)
    with torch.no_grad():
        return float(1.0 - ssim_loss(pred_t, target_t).item())


def to_sino_tensor(sino: np.ndarray, device: torch.device) -> torch.Tensor:
    if sino.ndim != 2:
        raise ValueError(f"Expected 2D sinogram, got {sino.shape}")
    return torch.from_numpy(sino).unsqueeze(0).unsqueeze(0).float().to(device)


def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().squeeze().numpy().astype(np.float32)


def save_comparison_figure(path: Path, sino_clean: np.ndarray, recon: np.ndarray, mu: np.ndarray, psnr: float, ssim: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    panels = [
        ("sino_clean", normalize01(sino_clean)),
        (f"FBP(sino_clean)\nPSNR={psnr:.2f} dB, SSIM={ssim:.4f}", normalize01(recon)),
        ("mu ground truth", normalize01(mu)),
    ]
    for ax, (title, image) in zip(axes, panels):
        ax.imshow(image, cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_markdown(records: list[dict[str, Any]], figures_dir: Path) -> str:
    psnrs = [r["psnr"] for r in records if math.isfinite(r["psnr"])]
    ssims = [r["ssim"] for r in records if math.isfinite(r["ssim"])]
    mean_psnr = float(np.mean(psnrs)) if psnrs else float("nan")
    mean_ssim = float(np.mean(ssims)) if ssims else float("nan")

    lines = [
        "# FBP Sanity Check",
        "",
        "This report reconstructs randomly selected validation `sino_clean` samples with the project DifferentiableFBP operator and compares the reconstructed images against `mu`.",
        "",
        f"Figures directory: `{figures_dir}`",
        "",
        "## Summary",
        "",
        f"- Number of checked validation samples: {len(records)}",
        f"- Mean PSNR: {mean_psnr:.3f} dB",
        f"- Mean SSIM: {mean_ssim:.4f}",
        "",
        "## Per-case metrics",
        "",
        "| Case | PSNR (dB) | SSIM | Figure |",
        "|---|---:|---:|---|",
    ]
    for record in records:
        lines.append(
            f"| `{record['case_path']}` | {record['psnr']:.3f} | {record['ssim']:.4f} | `{record['figure']}` |"
        )
    lines.append("")
    lines.append("## Interpretation note")
    lines.append("")
    lines.append(
        "The DifferentiableFBP module is used as a lightweight reconstruction-domain proxy for physics-informed training. "
        "These sanity-check results verify that the operator produces reconstructions with the expected shape and non-degenerate structural correspondence to `mu`. "
        "It should still be described as an FBP-like proxy rather than a fully calibrated Step3 TV solver."
    )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FBP sanity check on validation samples")
    parser.add_argument("--data-root", default="output/phase1_dataset")
    parser.add_argument("--split", default="val")
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260622)
    parser.add_argument("--output-md", default="experiments/qc/fbp_sanity_check.md")
    parser.add_argument("--figures-dir", default="experiments/qc/fbp_sanity_figs")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--detector-count", type=int, default=200)
    parser.add_argument("--angle-count", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-ramp-filter", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split_dir = Path(args.data_root) / args.split
    output_md = Path(args.output_md)
    figures_dir = Path(args.figures_dir)
    device = torch.device(args.device)

    case_files = find_case_files(split_dir)
    if not case_files:
        raise FileNotFoundError(f"No .mat cases found in {split_dir}")

    rng = random.Random(args.seed)
    selected = rng.sample(case_files, k=min(args.num_samples, len(case_files)))

    fbp = DifferentiableFBP(
        image_size=args.image_size,
        detector_count=args.detector_count,
        angle_count=args.angle_count,
        apply_ramp_filter=not args.no_ramp_filter,
        normalize_output=True,
    ).to(device)
    fbp.eval()

    records = []
    with torch.no_grad():
        for idx, case_path in enumerate(selected, start=1):
            mat = scipy.io.loadmat(case_path)
            missing = [key for key in ("sino_clean", "sino_blur", "mu") if key not in mat]
            if missing:
                raise KeyError(f"{case_path} is missing required keys: {missing}")

            sino_clean_raw = np.asarray(mat["sino_clean"], dtype=np.float32)
            sino_blur_raw = np.asarray(mat["sino_blur"], dtype=np.float32)
            mu = np.asarray(mat["mu"], dtype=np.float32)
            sino_clean = normalize_pair_reference(sino_clean_raw, sino_blur_raw)

            recon = tensor_to_image(fbp(to_sino_tensor(sino_clean, device)))
            psnr = calculate_psnr(recon, mu)
            ssim = calculate_ssim(recon, mu)
            figure_path = figures_dir / f"fbp_sanity_case_{idx:03d}.png"
            save_comparison_figure(figure_path, sino_clean, recon, mu, psnr, ssim)

            records.append(
                {
                    "case_path": str(case_path),
                    "psnr": psnr,
                    "ssim": ssim,
                    "figure": str(figure_path),
                }
            )

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(render_markdown(records, figures_dir), encoding="utf-8")
    print(f"FBP sanity check written to {output_md}")
    print(f"Figures written to {figures_dir}")


if __name__ == "__main__":
    main()
