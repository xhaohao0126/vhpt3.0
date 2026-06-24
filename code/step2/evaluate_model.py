#!/usr/bin/env python3
"""Batch evaluation protocol for Step2 sinogram deblurring models.

For every case under ID/OOD/Real test folders, this script saves:
    old_step2_output.mat          raw blurred sinogram input
    new_step2_output.mat          network-enhanced sinogram output
    step3_old_reconstruction.mat  FBP reconstruction from old sinogram
    step3_new_reconstruction.mat  FBP reconstruction from new sinogram
    comparison_figure.png         2x3 visual report

Synthetic cases with ``mu`` ground truth report reconstruction PSNR/SSIM.
Real cases without ``mu`` are visualized without metrics.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_MODULE_PATH = PROJECT_ROOT / "code" / "step2" / "train_step2_torch.py"
PHYSICS_MODULE_PATH = PROJECT_ROOT / "code" / "physics" / "torch_fbp_loss.py"


def load_module(module_name: str, module_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {module_name} from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_train_module = load_module("train_step2_torch", TRAIN_MODULE_PATH)
_physics_module = load_module("torch_fbp_loss", PHYSICS_MODULE_PATH)
Step2TinyUNet = _train_module.Step2TinyUNet
DifferentiableFBP = _physics_module.DifferentiableFBP


def normalize01(array: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    mn = float(np.min(array))
    mx = float(np.max(array))
    if mx - mn < eps:
        return np.zeros_like(array, dtype=np.float32)
    return ((array - mn) / (mx - mn + eps)).astype(np.float32)


def normalize_like_training(sino_blur: np.ndarray, sino_clean: Optional[np.ndarray]) -> np.ndarray:
    sino_blur = np.asarray(sino_blur, dtype=np.float32)
    if sino_clean is None:
        return normalize01(sino_blur)

    sino_clean = np.asarray(sino_clean, dtype=np.float32)
    pair_min = float(min(np.min(sino_clean), np.min(sino_blur)))
    pair_max = float(max(np.max(sino_clean), np.max(sino_blur)))
    return ((sino_blur - pair_min) / (pair_max - pair_min + 1e-8)).astype(np.float32)


def to_model_tensor(sino: np.ndarray, device: torch.device) -> torch.Tensor:
    if sino.ndim != 2:
        raise ValueError(f"Expected 2D sinogram, got shape {sino.shape}")
    return torch.from_numpy(sino).unsqueeze(0).unsqueeze(0).float().to(device)


def tensor_to_array(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().squeeze().numpy().astype(np.float32)


def load_state_dict(model_path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unsupported checkpoint format in {model_path}")

    cleaned = {}
    for key, value in checkpoint.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        cleaned[key] = value
    return cleaned


def calculate_psnr(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0, eps: float = 1e-12) -> float:
    pred = normalize01(pred)
    target = normalize01(target)
    mse = float(np.mean((pred - target) ** 2))
    if mse < eps:
        return float("inf")
    return 20.0 * math.log10(data_range) - 10.0 * math.log10(mse)


def calculate_ssim(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    pred_t = torch.from_numpy(normalize01(pred)).unsqueeze(0).unsqueeze(0).float()
    target_t = torch.from_numpy(normalize01(target)).unsqueeze(0).unsqueeze(0).float()
    ssim_loss = _physics_module.SSIMLoss(data_range=data_range)
    with torch.no_grad():
        return float(1.0 - ssim_loss(pred_t, target_t).item())


def metric_suffix(recon: np.ndarray, mu: Optional[np.ndarray]) -> tuple[Optional[float], Optional[float], str]:
    if mu is None:
        return None, None, ""
    psnr = calculate_psnr(recon, mu)
    ssim = calculate_ssim(recon, mu)
    psnr_text = "inf" if math.isinf(psnr) else f"{psnr:.2f}"
    return psnr, ssim, f"\nPSNR={psnr_text} dB, SSIM={ssim:.4f}"


def save_mat(path: Path, key: str, value: np.ndarray, extra: Optional[dict[str, Any]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {key: np.asarray(value, dtype=np.float32)}
    if extra:
        payload.update(extra)
    scipy.io.savemat(path, payload)


def plot_panel(ax: plt.Axes, image: Optional[np.ndarray], title: str) -> None:
    ax.axis("off")
    ax.set_title(title)
    if image is None:
        ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes)
        return
    ax.imshow(np.asarray(image).squeeze(), cmap="gray")


def save_comparison_figure(
    output_path: Path,
    sino_blur: np.ndarray,
    sino_pred: np.ndarray,
    sino_clean: Optional[np.ndarray],
    recon_old: np.ndarray,
    recon_new: np.ndarray,
    mu: Optional[np.ndarray],
) -> dict[str, Optional[float]]:
    old_psnr, old_ssim, old_suffix = metric_suffix(recon_old, mu)
    new_psnr, new_ssim, new_suffix = metric_suffix(recon_new, mu)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    plot_panel(axes[0, 0], sino_blur, "Sino_blur")
    plot_panel(axes[0, 1], sino_pred, "Sino_pred")
    plot_panel(axes[0, 2], sino_clean, "Sino_clean (GT)")
    plot_panel(axes[1, 0], recon_old, f"Recon_old{old_suffix}")
    plot_panel(axes[1, 1], recon_new, f"Recon_new{new_suffix}")
    plot_panel(axes[1, 2], mu, "Mu (GT)")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)

    return {
        "old_recon_psnr": old_psnr,
        "old_recon_ssim": old_ssim,
        "new_recon_psnr": new_psnr,
        "new_recon_ssim": new_ssim,
    }


def find_case_files(split_dir: Path) -> list[Path]:
    nested = sorted(split_dir.glob("case_*/case_*.mat"))
    if nested:
        return nested
    return sorted(path for path in split_dir.glob("*.mat") if path.is_file())


def resolve_split_dirs(test_root: Path, split_names: list[str]) -> list[tuple[str, Path]]:
    resolved = []
    for split_name in split_names:
        candidates = [test_root / split_name]
        if split_name == "ID":
            candidates.append(test_root / "test_ID")
        elif split_name == "OOD":
            candidates.append(test_root / "test_OOD")
        for candidate in candidates:
            if candidate.exists() and candidate.is_dir():
                resolved.append((split_name, candidate))
                break
    return resolved


def process_case(
    case_path: Path,
    case_output_dir: Path,
    model: torch.nn.Module,
    fbp: torch.nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    mat = scipy.io.loadmat(case_path)
    if "sino_blur" not in mat:
        raise KeyError(f"{case_path} is missing required key 'sino_blur'")

    sino_blur_raw = np.asarray(mat["sino_blur"], dtype=np.float32)
    sino_clean_raw = np.asarray(mat["sino_clean"], dtype=np.float32) if "sino_clean" in mat else None
    mu_raw = np.asarray(mat["mu"], dtype=np.float32) if "mu" in mat else None

    sino_blur_model = normalize_like_training(sino_blur_raw, sino_clean_raw)
    sino_clean_plot = normalize_like_training(sino_clean_raw, sino_clean_raw) if sino_clean_raw is not None else None
    mu_plot = normalize01(mu_raw) if mu_raw is not None else None

    with torch.no_grad():
        sino_blur_tensor = to_model_tensor(sino_blur_model, device)
        sino_pred_tensor = model(sino_blur_tensor)
        recon_old_tensor = fbp(sino_blur_tensor)
        recon_new_tensor = fbp(sino_pred_tensor)

    sino_pred = tensor_to_array(sino_pred_tensor)
    recon_old = tensor_to_array(recon_old_tensor)
    recon_new = tensor_to_array(recon_new_tensor)

    save_mat(case_output_dir / "old_step2_output.mat", "sino_blur", sino_blur_model, {"source_case": str(case_path)})
    save_mat(case_output_dir / "new_step2_output.mat", "sino_pred", sino_pred, {"source_case": str(case_path)})
    save_mat(case_output_dir / "step3_old_reconstruction.mat", "recon_old", recon_old, {"source_case": str(case_path)})
    save_mat(case_output_dir / "step3_new_reconstruction.mat", "recon_new", recon_new, {"source_case": str(case_path)})

    metrics = save_comparison_figure(
        case_output_dir / "comparison_figure.png",
        sino_blur_model,
        sino_pred,
        sino_clean_plot,
        recon_old,
        recon_new,
        mu_plot,
    )

    return {
        "case_path": str(case_path),
        "output_dir": str(case_output_dir),
        "has_ground_truth": mu_raw is not None,
        **metrics,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Step2 model on ID/OOD/Real test folders")
    parser.add_argument("--model-pth", "--model-path", required=True, help="Path to trained PyTorch model weights")
    parser.add_argument("--test-root", required=True, help="Root containing ID/OOD/Real or test_ID/test_OOD folders")
    parser.add_argument("--output-dir", default="experiments/results/phase3_phase4_eval")
    parser.add_argument("--splits", nargs="+", default=["ID", "OOD", "Real"], help="Split names to evaluate")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--detector-count", type=int, default=200)
    parser.add_argument("--angle-count", type=int, default=100)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-ramp-filter", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model_pth)
    test_root = Path(args.test_root)
    output_dir = Path(args.output_dir)
    device = torch.device(args.device)

    if not model_path.exists():
        raise FileNotFoundError(f"Model weights not found: {model_path}")
    if not test_root.exists():
        raise FileNotFoundError(f"Test root not found: {test_root}")

    model = Step2TinyUNet(base_channels=args.base_channels).to(device)
    model.load_state_dict(load_state_dict(model_path, device))
    model.eval()

    fbp = DifferentiableFBP(
        image_size=args.image_size,
        detector_count=args.detector_count,
        angle_count=args.angle_count,
        apply_ramp_filter=not args.no_ramp_filter,
        normalize_output=True,
    ).to(device)
    fbp.eval()

    split_dirs = resolve_split_dirs(test_root, args.splits)
    if not split_dirs:
        raise FileNotFoundError(f"No requested split folders found under {test_root}: {args.splits}")

    records = []
    for split_name, split_dir in split_dirs:
        case_files = find_case_files(split_dir)
        if not case_files:
            print(f"[WARN] No .mat cases found in {split_dir}; skipping")
            continue

        print(f"Evaluating {split_name}: {len(case_files)} cases from {split_dir}")
        for case_path in case_files:
            case_output_dir = output_dir / split_name / case_path.parent.name
            record = process_case(case_path, case_output_dir, model, fbp, device)
            record["split"] = split_name
            records.append(record)
            print(f"  saved {split_name}/{case_path.parent.name}")

    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "records": records}, f, indent=2, ensure_ascii=False)

    gt_records = [r for r in records if r["has_ground_truth"]]
    if gt_records:
        new_psnr = [r["new_recon_psnr"] for r in gt_records if r["new_recon_psnr"] is not None]
        new_ssim = [r["new_recon_ssim"] for r in gt_records if r["new_recon_ssim"] is not None]
        print(
            "Evaluation complete: "
            f"cases={len(records)}, GT cases={len(gt_records)}, "
            f"mean new PSNR={float(np.mean(new_psnr)):.3f}, "
            f"mean new SSIM={float(np.mean(new_ssim)):.4f}"
        )
    else:
        print(f"Evaluation complete: cases={len(records)}, no GT metrics computed")


if __name__ == "__main__":
    main()
