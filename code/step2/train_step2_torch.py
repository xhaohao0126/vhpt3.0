#!/usr/bin/env python3
"""Train a PyTorch Step2 deblurring network with physics-informed loss.

The expected dataset format is the Phase 1 fixed-split layout:

    data_root/train/case_001/case_001.mat
    data_root/val/case_001/case_001.mat

Each .mat file must contain:
    mu, sino_clean, sino_blur
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOSS_MODULE_PATH = PROJECT_ROOT / "code" / "physics" / "torch_fbp_loss.py"
_loss_spec = importlib.util.spec_from_file_location("torch_fbp_loss", LOSS_MODULE_PATH)
if _loss_spec is None or _loss_spec.loader is None:
    raise ImportError(f"Cannot load physics loss module from {LOSS_MODULE_PATH}")
_loss_module = importlib.util.module_from_spec(_loss_spec)
_loss_spec.loader.exec_module(_loss_module)
CompositePhysicsLoss = _loss_module.CompositePhysicsLoss


class Step2MatDataset(Dataset):
    """Load Phase 1 Step2 .mat cases as PyTorch tensors."""

    def __init__(self, split_dir: str | Path, normalize: bool = True) -> None:
        self.split_dir = Path(split_dir)
        self.normalize = normalize
        self.case_paths = sorted(self.split_dir.glob("case_*/case_*.mat"))
        if not self.case_paths:
            raise FileNotFoundError(f"No case_*/case_*.mat files found under {self.split_dir}")

    def __len__(self) -> int:
        return len(self.case_paths)

    @staticmethod
    def _normalize01(array: np.ndarray) -> np.ndarray:
        array = np.asarray(array, dtype=np.float32)
        mn = float(array.min())
        mx = float(array.max())
        if mx - mn < 1e-8:
            return np.zeros_like(array, dtype=np.float32)
        return (array - mn) / (mx - mn)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        path = self.case_paths[idx]
        mat = scipy.io.loadmat(path)
        required = ["mu", "sino_clean", "sino_blur"]
        missing = [key for key in required if key not in mat]
        if missing:
            raise KeyError(f"{path} is missing keys: {missing}")

        mu = np.asarray(mat["mu"], dtype=np.float32)
        sino_clean = np.asarray(mat["sino_clean"], dtype=np.float32)
        sino_blur = np.asarray(mat["sino_blur"], dtype=np.float32)

        if self.normalize:
            mu = self._normalize01(mu)
            pair_min = float(min(sino_clean.min(), sino_blur.min()))
            pair_max = float(max(sino_clean.max(), sino_blur.max()))
            sino_clean = (sino_clean - pair_min) / (pair_max - pair_min + 1e-8)
            sino_blur = (sino_blur - pair_min) / (pair_max - pair_min + 1e-8)

        return {
            "mu": torch.from_numpy(mu).unsqueeze(0).float(),
            "sino_clean": torch.from_numpy(sino_clean).unsqueeze(0).float(),
            "sino_blur": torch.from_numpy(sino_blur).unsqueeze(0).float(),
            "case_path": str(path),
        }


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Step2TinyUNet(nn.Module):
    """Small U-Net for sinogram deblurring sanity tests and Phase 2 baselines."""

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        self.enc1 = ConvBlock(1, base_channels)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(base_channels, base_channels * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(base_channels * 2, base_channels * 4)
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base_channels * 2, base_channels)
        self.out = nn.Conv2d(base_channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))
        d2 = self.up2(b)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        return torch.sigmoid(self.out(d1))


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def tensor_to_numpy_image(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().squeeze().numpy()


def save_debug_figure(
    output_path: Path,
    sino_blur: torch.Tensor,
    sino_clean: torch.Tensor,
    sino_pred: torch.Tensor,
    mu: torch.Tensor,
    img_pred: Optional[torch.Tensor],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ncols = 5 if img_pred is not None else 4
    fig, axes = plt.subplots(1, ncols, figsize=(4 * ncols, 4))
    panels = [
        ("sino_blur", tensor_to_numpy_image(sino_blur)),
        ("sino_clean", tensor_to_numpy_image(sino_clean)),
        ("sino_pred", tensor_to_numpy_image(sino_pred)),
        ("mu", tensor_to_numpy_image(mu)),
    ]
    if img_pred is not None:
        panels.append(("FBP(sino_pred)", tensor_to_numpy_image(img_pred)))

    for ax, (title, image) in zip(axes, panels):
        ax.imshow(image, cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PyTorch Step2 with composite physics loss")
    parser.add_argument("--data-root", default="output/phase1_dataset")
    parser.add_argument("--output-dir", default="experiments/results/step2_torch_phase2")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--physics-metric", choices=["mse", "l1", "ssim", "mse_ssim"], default="mse")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--detector-count", type=int, default=200)
    parser.add_argument("--angle-count", type=int, default=100)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260622)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--smoke-overfit", action="store_true")
    parser.add_argument("--no-ramp-filter", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = Step2MatDataset(Path(args.data_root) / "train")
    if args.smoke_overfit:
        sample_count = args.max_train_samples or min(2, len(train_dataset))
        train_dataset = Subset(train_dataset, list(range(sample_count)))
    elif args.max_train_samples is not None:
        train_dataset = Subset(train_dataset, list(range(min(args.max_train_samples, len(train_dataset)))))

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=not args.smoke_overfit, num_workers=0)

    model = Step2TinyUNet(base_channels=args.base_channels).to(device)
    criterion = CompositePhysicsLoss(
        alpha=args.alpha,
        beta=args.beta,
        data_loss_type="mse",
        physics_metric=args.physics_metric,
        image_size=args.image_size,
        detector_count=args.detector_count,
        angle_count=args.angle_count,
        apply_ramp_filter=not args.no_ramp_filter,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    first_batch = next(iter(train_loader))
    print("Shape check:")
    print("  sino_blur ", tuple(first_batch["sino_blur"].shape))
    print("  sino_clean", tuple(first_batch["sino_clean"].shape))
    print("  mu        ", tuple(first_batch["mu"].shape))
    print(f"Device: {device}")

    history: list[dict[str, float]] = []
    last_batch = None
    last_pred = None
    last_loss_dict = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = []
        data_losses = []
        physics_losses = []

        for batch in train_loader:
            sino_blur = batch["sino_blur"].to(device)
            sino_clean = batch["sino_clean"].to(device)
            mu = batch["mu"].to(device)

            optimizer.zero_grad(set_to_none=True)
            sino_pred = model(sino_blur)
            loss, loss_dict = criterion(sino_pred, sino_clean, mu)
            loss.backward()
            optimizer.step()

            totals.append(float(loss.detach().cpu()))
            data_losses.append(float(loss_dict["data_loss"].cpu()))
            physics_losses.append(float(loss_dict["physics_loss"].cpu()))
            last_batch = batch
            last_pred = sino_pred.detach().cpu()
            last_loss_dict = loss_dict

        record = {
            "epoch": epoch,
            "total_loss": float(np.mean(totals)),
            "data_loss": float(np.mean(data_losses)),
            "physics_loss": float(np.mean(physics_losses)),
        }
        history.append(record)
        print(
            f"Epoch {epoch:03d}/{args.epochs} "
            f"Total={record['total_loss']:.6f} "
            f"Data={record['data_loss']:.6f} "
            f"Physics={record['physics_loss']:.6f}"
        )

    torch.save(model.state_dict(), output_dir / "step2_torch_model.pt")
    with open(output_dir / "training_log.json", "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "history": history}, f, indent=2)

    if last_batch is not None and last_pred is not None:
        img_pred = None
        if last_loss_dict is not None and "img_pred" in last_loss_dict:
            img_pred = last_loss_dict["img_pred"].cpu()
        save_debug_figure(
            output_dir / "comparison_figure.png",
            last_batch["sino_blur"][0],
            last_batch["sino_clean"][0],
            last_pred[0],
            last_batch["mu"][0],
            img_pred[0] if img_pred is not None else None,
        )

    final = history[-1]
    print(
        "Training complete: "
        f"total={final['total_loss']:.6f}, "
        f"data={final['data_loss']:.6f}, "
        f"physics={final['physics_loss']:.6f}"
    )


if __name__ == "__main__":
    main()
