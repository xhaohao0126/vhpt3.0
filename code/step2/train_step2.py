#!/usr/bin/env python3
"""Full Phase 2 PyTorch training entrypoint for Step2 sinogram deblurring.

The training objective supports both ablation settings:

    Baseline: Loss = alpha * Data_Loss(sino_pred, sino_clean)
    Ours:     Loss = alpha * Data_Loss(sino_pred, sino_clean)
                    + beta * Physics_Loss(FBP(sino_pred), mu)

Data layout is the fixed Phase 1 dataset:

    data_root/train/case_001/case_001.mat
    data_root/val/case_001/case_001.mat

Each .mat file must contain ``mu``, ``sino_clean`` and ``sino_blur``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import scipy.io
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.tensorboard import SummaryWriter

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
CompositePhysicsLoss = _physics_module.CompositePhysicsLoss
DifferentiableFBP = _physics_module.DifferentiableFBP
SSIMLoss = _physics_module.SSIMLoss


class Step2MatDataset(Dataset):
    """Load fixed Phase 1 .mat cases as normalized PyTorch tensors."""

    def __init__(self, split_dir: str | Path, normalize: bool = True) -> None:
        self.split_dir = Path(split_dir)
        self.normalize = normalize
        self.case_paths = sorted(self.split_dir.glob("case_*/case_*.mat"))
        if not self.case_paths:
            raise FileNotFoundError(f"No case_*/case_*.mat files found under {self.split_dir}")

    def __len__(self) -> int:
        return len(self.case_paths)

    @staticmethod
    def _normalize01(array: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        array = np.asarray(array, dtype=np.float32)
        mn = float(array.min())
        mx = float(array.max())
        if mx - mn < eps:
            return np.zeros_like(array, dtype=np.float32)
        return ((array - mn) / (mx - mn + eps)).astype(np.float32)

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
            sino_clean = ((sino_clean - pair_min) / (pair_max - pair_min + 1e-8)).astype(np.float32)
            sino_blur = ((sino_blur - pair_min) / (pair_max - pair_min + 1e-8)).astype(np.float32)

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


class Step2UNet(nn.Module):
    """Compact U-Net for sinogram deblurring experiments."""

    def __init__(self, base_channels: int = 16) -> None:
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
        bottleneck = self.bottleneck(self.pool2(e2))
        d2 = self.up2(bottleneck)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        return torch.sigmoid(self.out(d1))


class EarlyStopping:
    def __init__(self, patience: int, min_delta: float = 0.0) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.bad_epochs = 0

    def step(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience


def str2bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.lower()
    if lowered in {"true", "1", "yes", "y", "on"}:
        return True
    if lowered in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got {value}")


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def maybe_subset(dataset: Dataset, max_samples: Optional[int]) -> Dataset:
    if max_samples is None:
        return dataset
    return Subset(dataset, list(range(min(max_samples, len(dataset)))))


def psnr_from_mse(mse: float, data_range: float = 1.0, eps: float = 1e-12) -> float:
    if mse < eps:
        return float("inf")
    return 20.0 * math.log10(data_range) - 10.0 * math.log10(mse)


def build_criterion(args: argparse.Namespace, use_physics_loss: bool) -> nn.Module:
    beta = args.beta if use_physics_loss else 0.0
    return CompositePhysicsLoss(
        alpha=args.alpha,
        beta=beta,
        data_loss_type=args.data_loss,
        physics_metric=args.physics_metric,
        image_size=args.image_size,
        detector_count=args.detector_count,
        angle_count=args.angle_count,
        apply_ramp_filter=not args.no_ramp_filter,
        normalize_fbp_output=True,
        normalize_mu=True,
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)

    totals = []
    data_losses = []
    physics_losses = []
    sino_mses = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch in loader:
            sino_blur = batch["sino_blur"].to(device)
            sino_clean = batch["sino_clean"].to(device)
            mu = batch["mu"].to(device)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            sino_pred = model(sino_blur)
            loss, loss_dict = criterion(sino_pred, sino_clean, mu)

            if is_train:
                loss.backward()
                optimizer.step()

            sino_mse = torch.mean((sino_pred.detach() - sino_clean) ** 2)
            totals.append(float(loss.detach().cpu()))
            data_losses.append(float(loss_dict["data_loss"].cpu()))
            physics_losses.append(float(loss_dict["physics_loss"].cpu()))
            sino_mses.append(float(sino_mse.cpu()))

    mean_sino_mse = float(np.mean(sino_mses))
    return {
        "loss": float(np.mean(totals)),
        "data_loss": float(np.mean(data_losses)),
        "physics_loss": float(np.mean(physics_losses)),
        "sino_mse": mean_sino_mse,
        "psnr": psnr_from_mse(mean_sino_mse),
    }


def save_best_model(path: Path, model: nn.Module) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_val_loss: float,
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "args": vars(args),
        },
        path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Baseline/Ours Step2 models with optional physics-informed loss")
    parser.add_argument("--data-root", default="output/phase1_dataset")
    parser.add_argument("--output-dir", default="experiments/results/step2_phase2_ours")
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--use-physics-loss", type=str2bool, default=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--data-loss", choices=["mse", "l1"], default="mse")
    parser.add_argument("--physics-metric", choices=["mse", "l1", "ssim", "mse_ssim"], default="mse")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--detector-count", type=int, default=200)
    parser.add_argument("--angle-count", type=int, default=100)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min-delta", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=20260622)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--no-ramp-filter", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device)
    experiment_name = args.experiment_name or ("ours" if args.use_physics_loss else "baseline")
    output_dir = Path(args.output_dir) / experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = maybe_subset(Step2MatDataset(Path(args.data_root) / "train"), args.max_train_samples)
    val_dataset = maybe_subset(Step2MatDataset(Path(args.data_root) / "val"), args.max_val_samples)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = Step2UNet(base_channels=args.base_channels).to(device)
    criterion = build_criterion(args, args.use_physics_loss).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    early_stopping = EarlyStopping(patience=args.patience, min_delta=args.min_delta)
    writer = SummaryWriter(log_dir=str(output_dir / "tensorboard"))

    config = vars(args).copy()
    config["experiment_name"] = experiment_name
    config["effective_beta"] = args.beta if args.use_physics_loss else 0.0
    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"Experiment: {experiment_name}")
    print(f"Device: {device}")
    print(f"Train cases: {len(train_dataset)}, Val cases: {len(val_dataset)}")
    print(f"Loss: alpha={args.alpha}, beta={config['effective_beta']}, use_physics_loss={args.use_physics_loss}")

    history: list[dict[str, float | int]] = []
    best_val_loss = float("inf")

    try:
        for epoch in range(1, args.epochs + 1):
            train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
            val_metrics = run_epoch(model, val_loader, criterion, device, optimizer=None)

            record = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_data_loss": train_metrics["data_loss"],
                "train_physics_loss": train_metrics["physics_loss"],
                "train_psnr": train_metrics["psnr"],
                "val_loss": val_metrics["loss"],
                "val_data_loss": val_metrics["data_loss"],
                "val_physics_loss": val_metrics["physics_loss"],
                "val_psnr": val_metrics["psnr"],
            }
            history.append(record)

            writer.add_scalar("loss/train_loss", train_metrics["loss"], epoch)
            writer.add_scalar("loss/train_data_loss", train_metrics["data_loss"], epoch)
            writer.add_scalar("loss/train_physics_loss", train_metrics["physics_loss"], epoch)
            writer.add_scalar("loss/val_loss", val_metrics["loss"], epoch)
            writer.add_scalar("loss/val_data_loss", val_metrics["data_loss"], epoch)
            writer.add_scalar("loss/val_physics_loss", val_metrics["physics_loss"], epoch)
            writer.add_scalar("metrics/train_psnr", train_metrics["psnr"], epoch)
            writer.add_scalar("metrics/val_psnr", val_metrics["psnr"], epoch)

            print(
                f"Epoch {epoch:03d}/{args.epochs} "
                f"train_loss={train_metrics['loss']:.6f} "
                f"val_loss={val_metrics['loss']:.6f} "
                f"val_psnr={val_metrics['psnr']:.3f} "
                f"train_data={train_metrics['data_loss']:.6f} "
                f"train_phys={train_metrics['physics_loss']:.6f}"
            )

            if val_metrics["loss"] < best_val_loss - args.min_delta:
                best_val_loss = val_metrics["loss"]
                save_best_model(output_dir / "best_model.pt", model)
                save_checkpoint(output_dir / "best_checkpoint.pt", model, optimizer, epoch, best_val_loss, args)

            if early_stopping.step(val_metrics["loss"]):
                print(f"Early stopping at epoch {epoch}; best_val_loss={best_val_loss:.6f}")
                break
    finally:
        writer.close()

    torch.save(model.state_dict(), output_dir / "last_model.pt")
    with open(output_dir / "training_log.json", "w", encoding="utf-8") as f:
        json.dump({"config": config, "history": history, "best_val_loss": best_val_loss}, f, indent=2)

    print(f"Training complete. Best model: {output_dir / 'best_model.pt'}")


if __name__ == "__main__":
    main()
