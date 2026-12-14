#!/usr/bin/env python3
"""Generate publication-ready comparison figures for Step2 experiments.

The script compares Baseline and Ours on representative ID/OOD/Real cases.
It first tries to reuse saved evaluation `.mat` artifacts. If case-level artifacts
are unavailable, it reconstructs them from the model paths and original case
paths stored in `evaluation_summary.json`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_MODULE_PATH = PROJECT_ROOT / "code" / "step2" / "train_step2_torch.py"
PHYSICS_MODULE_PATH = PROJECT_ROOT / "code" / "physics" / "torch_fbp_loss.py"

CASE_SELECTION = {
    "ID": "case_005",
    "OOD": "case_012",
    "Real": "case_001",
}

FIGURE_NAMES = {
    "ID": "fig_ID_comparison.png",
    "OOD": "fig_OOD_comparison.png",
    "Real": "fig_Real_comparison.png",
}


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


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Evaluation summary not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data.get("records"), list):
        raise KeyError(f"{path} does not contain a valid records list")
    return data


def normalize01(array: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(array, dtype=np.float32).squeeze()
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    mn = float(np.min(finite))
    mx = float(np.max(finite))
    if mx - mn < eps:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mn) / (mx - mn + eps)).astype(np.float32)


def normalize_like_training(sino_blur: np.ndarray, sino_clean: Optional[np.ndarray]) -> np.ndarray:
    sino_blur = np.asarray(sino_blur, dtype=np.float32)
    if sino_clean is None:
        return normalize01(sino_blur)
    sino_clean = np.asarray(sino_clean, dtype=np.float32)
    pair_min = float(min(np.min(sino_clean), np.min(sino_blur)))
    pair_max = float(max(np.max(sino_clean), np.max(sino_blur)))
    return ((sino_blur - pair_min) / (pair_max - pair_min + 1e-8)).astype(np.float32)


def find_record(summary: dict[str, Any], split: str, case_id: str) -> Optional[dict[str, Any]]:
    for record in summary["records"]:
        if record.get("split") != split:
            continue
        output_dir = Path(record.get("output_dir", ""))
        case_path = Path(record.get("case_path", ""))
        if output_dir.name == case_id or case_path.parent.name == case_id:
            return record
    return None


def load_mat_array(path: Path, preferred_keys: tuple[str, ...]) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    mat = scipy.io.loadmat(path)
    for key in preferred_keys:
        if key in mat:
            return np.asarray(mat[key], dtype=np.float32).squeeze()
    for key, value in mat.items():
        if key.startswith("__"):
            continue
        arr = np.asarray(value)
        if arr.ndim >= 2 and np.issubdtype(arr.dtype, np.number):
            return arr.astype(np.float32).squeeze()
    return None


def load_state_dict(model_path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unsupported checkpoint format: {model_path}")
    cleaned = {}
    for key, value in checkpoint.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        cleaned[key] = value
    return cleaned


def to_sino_tensor(sino: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.asarray(sino, dtype=np.float32)).unsqueeze(0).unsqueeze(0).to(device)


def infer_reconstruction(
    summary: dict[str, Any],
    record: dict[str, Any],
    device: torch.device,
) -> np.ndarray:
    args = summary.get("args", {})
    model_path = Path(args.get("model_pth", args.get("model_path", "")))
    if not model_path.exists():
        raise FileNotFoundError(f"Model path in summary does not exist: {model_path}")

    case_path = Path(record["case_path"])
    mat = scipy.io.loadmat(case_path)
    sino_blur_raw = np.asarray(mat["sino_blur"], dtype=np.float32)
    sino_clean_raw = np.asarray(mat["sino_clean"], dtype=np.float32) if "sino_clean" in mat else None
    sino_blur = normalize_like_training(sino_blur_raw, sino_clean_raw)

    model = Step2TinyUNet(base_channels=int(args.get("base_channels", 16))).to(device)
    model.load_state_dict(load_state_dict(model_path, device))
    model.eval()

    fbp = DifferentiableFBP(
        image_size=int(args.get("image_size", 128)),
        detector_count=int(args.get("detector_count", 200)),
        angle_count=int(args.get("angle_count", 100)),
        apply_ramp_filter=not bool(args.get("no_ramp_filter", False)),
        normalize_output=True,
    ).to(device)
    fbp.eval()

    with torch.no_grad():
        sino_tensor = to_sino_tensor(sino_blur, device)
        sino_pred = model(sino_tensor)
        recon = fbp(sino_pred)
    return recon.detach().cpu().squeeze().numpy().astype(np.float32)


def get_reconstruction(
    summary: dict[str, Any],
    record: Optional[dict[str, Any]],
    device: torch.device,
) -> Optional[np.ndarray]:
    if record is None:
        return None
    output_dir = Path(record.get("output_dir", ""))
    saved_recon = load_mat_array(output_dir / "step3_new_reconstruction.mat", ("recon_new", "img", "mu"))
    if saved_recon is not None:
        return saved_recon
    return infer_reconstruction(summary, record, device)


def get_ground_truth(record: Optional[dict[str, Any]]) -> Optional[np.ndarray]:
    if record is None or not record.get("has_ground_truth", False):
        return None
    case_path = Path(record["case_path"])
    if not case_path.exists():
        return None
    mat = scipy.io.loadmat(case_path)
    if "mu" not in mat:
        return None
    return np.asarray(mat["mu"], dtype=np.float32).squeeze()


def make_placeholder_figure(output_path: Path, split: str, case_id: str, message: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.axis("off")
    ax.text(
        0.5,
        0.5,
        f"{split} {case_id}\n{message}",
        ha="center",
        va="center",
        fontsize=12,
        wrap=True,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def add_image(ax: plt.Axes, image: Optional[np.ndarray], title: str, cmap: str = "gray", vmin: float = 0.0, vmax: float = 1.0) -> Any:
    ax.set_title(title, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    if image is None:
        ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes)
        return None
    return ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax)


def save_publication_figure(
    output_path: Path,
    split: str,
    case_id: str,
    gt: Optional[np.ndarray],
    baseline_recon: Optional[np.ndarray],
    ours_recon: Optional[np.ndarray],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    gt_n = normalize01(gt) if gt is not None else None
    baseline_n = normalize01(baseline_recon) if baseline_recon is not None else None
    ours_n = normalize01(ours_recon) if ours_recon is not None else None
    error_map = np.abs(ours_n - gt_n) if gt_n is not None and ours_n is not None else None

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.7), constrained_layout=True)
    fig.suptitle(f"{split} representative case: {case_id}", fontsize=13, y=1.02)

    images = [
        add_image(axes[0], gt_n, "Ground Truth (Mu)", "gray"),
        add_image(axes[1], baseline_n, "Baseline Recon", "gray"),
        add_image(axes[2], ours_n, "Ours Recon", "gray"),
        add_image(axes[3], error_map, "Error Map (Ours vs GT)", "magma", 0.0, float(np.max(error_map)) if error_map is not None else 1.0),
    ]

    for ax, image in zip(axes, images):
        if image is not None:
            cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02)
            cbar.ax.tick_params(labelsize=8)

    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def resolve_summary_path(primary_dir: str, fallback_dir: str) -> Path:
    primary = Path(primary_dir) / "evaluation_summary.json"
    if primary.exists():
        return primary
    fallback = Path(fallback_dir) / "evaluation_summary.json"
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Neither {primary} nor {fallback} exists")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate publication-ready Step2 comparison figures")
    parser.add_argument("--baseline-dir", default="experiments/results/eval_baseline")
    parser.add_argument("--ours-dir", default="experiments/results/eval_ours")
    parser.add_argument("--baseline-fallback-dir", default="experiments/results/phase3_phase4_eval")
    parser.add_argument("--ours-fallback-dir", default="experiments/results/phase3_phase4_eval_stronger")
    parser.add_argument("--output-dir", default="paper/figures")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)

    baseline_summary_path = resolve_summary_path(args.baseline_dir, args.baseline_fallback_dir)
    ours_summary_path = resolve_summary_path(args.ours_dir, args.ours_fallback_dir)
    baseline_summary = load_json(baseline_summary_path)
    ours_summary = load_json(ours_summary_path)

    print(f"Baseline summary: {baseline_summary_path}")
    print(f"Ours summary: {ours_summary_path}")

    for split, case_id in CASE_SELECTION.items():
        output_path = output_dir / FIGURE_NAMES[split]
        baseline_record = find_record(baseline_summary, split, case_id)
        ours_record = find_record(ours_summary, split, case_id)

        if baseline_record is None and ours_record is None:
            make_placeholder_figure(output_path, split, case_id, "No matching evaluation record was found.")
            print(f"Wrote placeholder: {output_path}")
            continue

        gt = get_ground_truth(ours_record)
        if gt is None:
            gt = get_ground_truth(baseline_record)
        try:
            baseline_recon = get_reconstruction(baseline_summary, baseline_record, device)
            ours_recon = get_reconstruction(ours_summary, ours_record, device)
            save_publication_figure(output_path, split, case_id, gt, baseline_recon, ours_recon)
            print(f"Wrote figure: {output_path}")
        except Exception as exc:  # noqa: BLE001
            make_placeholder_figure(output_path, split, case_id, f"Figure generation failed: {exc}")
            print(f"Wrote failure placeholder: {output_path}")


if __name__ == "__main__":
    main()
