"""PyTorch physics-informed loss for Step2 sinogram deblurring.

This module provides a differentiable FBP-like reconstruction proxy based on
``torch.nn.functional.grid_sample`` and a composite loss:

    total = alpha * data_loss(sino_pred, sino_clean)
          + beta * physics_loss(FBP(sino_pred), mu)

Expected tensor layouts:
    sino_pred, sino_clean: (B, 1, detector_count, angle_count)
    mu:                   (B, 1, image_size, image_size)
"""

from __future__ import annotations

import math
from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DifferentiableFBP(nn.Module):
    """Lightweight differentiable FBP-like layer implemented in PyTorch.

    This implementation is intended as a reconstruction-domain training proxy.
    It is differentiable and dependency-light, but it is not a fully calibrated
    replacement for the MATLAB Step3 solver.
    """

    def __init__(
        self,
        image_size: int = 128,
        detector_count: int = 200,
        angle_count: int = 100,
        angles: Optional[torch.Tensor] = None,
        apply_ramp_filter: bool = True,
        normalize_output: bool = True,
        eps: float = 1e-8,
        geometry: Literal["legacy", "angles_only", "aligned"] = "aligned",
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.detector_count = detector_count
        self.angle_count = angle_count
        self.apply_ramp_filter = apply_ramp_filter
        self.normalize_output = normalize_output
        self.eps = eps

        if geometry not in ("legacy", "angles_only", "aligned"):
            raise ValueError(f"Unknown geometry {geometry}")
        self.geometry = geometry
        if angles is None:
            if geometry == "legacy":
                angles = torch.linspace(0.0, math.pi, angle_count)
            else:
                angles = torch.arange(angle_count) * (math.pi / angle_count)
        elif angles.numel() != angle_count:
            raise ValueError(f"angles has {angles.numel()} values, expected {angle_count}")

        self.register_buffer("angles", angles.float())

        # cv2.resize maps i to (i + .5) * D / N - .5 in detector pixels.
        coords = (torch.arange(image_size) + 0.5) * (2.0 / image_size) - 1.0
        if geometry != "aligned":
            coords = torch.linspace(-1.0, 1.0, image_size)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("xx", xx.float())
        self.register_buffer("yy", yy.float())
        theta = self.angles[:, None, None]
        t = xx.to(theta) * theta.cos() + yy.to(theta) * theta.sin()
        self.register_buffer("grid", torch.stack([torch.zeros_like(t), t], -1), persistent=False)

    def ramp_filter(self, sino: torch.Tensor) -> torch.Tensor:
        """Apply a simple Ram-Lak ramp filter along the detector dimension."""
        _, channels, detector_count, _ = sino.shape
        if channels != 1:
            raise ValueError(f"Expected one sinogram channel, got {channels}")

        freq = torch.fft.fftfreq(detector_count, device=sino.device, dtype=sino.dtype)
        ramp = torch.abs(freq).view(1, 1, detector_count, 1)
        sino_fft = torch.fft.fft(sino, dim=2)
        return torch.fft.ifft(sino_fft * ramp, dim=2).real

    @staticmethod
    def _minmax_normalize_per_sample(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        batch_size = x.shape[0]
        flat = x.reshape(batch_size, -1)
        x_min = flat.min(dim=1).values.view(batch_size, 1, 1, 1)
        x_max = flat.max(dim=1).values.view(batch_size, 1, 1, 1)
        return (x - x_min) / (x_max - x_min + eps)

    def backproject(self, sino: torch.Tensor) -> torch.Tensor:
        """Backproject sinograms using differentiable bilinear sampling."""
        batch_size, _, detector_count, angle_count = sino.shape
        if detector_count != self.detector_count:
            raise ValueError(f"Expected detector_count={self.detector_count}, got {detector_count}")
        if angle_count != self.angle_count:
            raise ValueError(f"Expected angle_count={self.angle_count}, got {angle_count}")

        # Treat angles as batches and samples as channels to reuse one sampling grid.
        projections = sino.permute(3, 0, 2, 1).contiguous()
        sampled = F.grid_sample(
            projections, self.grid.to(sino), mode="bilinear", padding_mode="zeros",
            align_corners=self.geometry != "aligned",
        )
        img = sampled.sum(0).unsqueeze(1)

        img = img * (math.pi / max(self.angle_count, 1))
        if self.normalize_output:
            img = self._minmax_normalize_per_sample(img, self.eps)
        return img

    def forward(self, sino: torch.Tensor) -> torch.Tensor:
        if sino.ndim != 4:
            raise ValueError(f"Expected sino shape (B, 1, D, A), got {tuple(sino.shape)}")
        if self.apply_ramp_filter:
            sino = self.ramp_filter(sino)
        return self.backproject(sino)


class SSIMLoss(nn.Module):
    """Differentiable single-channel SSIM loss returning ``1 - SSIM``."""

    def __init__(
        self,
        window_size: int = 11,
        sigma: float = 1.5,
        data_range: float = 1.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.data_range = data_range
        self.eps = eps
        self.register_buffer("kernel", self._create_gaussian_kernel(window_size, sigma))

    @staticmethod
    def _create_gaussian_kernel(window_size: int, sigma: float) -> torch.Tensor:
        coords = torch.arange(window_size).float() - window_size // 2
        gaussian = torch.exp(-(coords**2) / (2 * sigma**2))
        gaussian = gaussian / gaussian.sum()
        kernel_2d = torch.outer(gaussian, gaussian)
        return kernel_2d.view(1, 1, window_size, window_size)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if x.shape != y.shape:
            raise ValueError(f"SSIM inputs must have same shape, got {tuple(x.shape)} and {tuple(y.shape)}")

        kernel = self.kernel.to(device=x.device, dtype=x.dtype)
        padding = self.window_size // 2

        mu_x = F.conv2d(x, kernel, padding=padding)
        mu_y = F.conv2d(y, kernel, padding=padding)

        mu_x_sq = mu_x.pow(2)
        mu_y_sq = mu_y.pow(2)
        mu_xy = mu_x * mu_y

        sigma_x_sq = F.conv2d(x * x, kernel, padding=padding) - mu_x_sq
        sigma_y_sq = F.conv2d(y * y, kernel, padding=padding) - mu_y_sq
        sigma_xy = F.conv2d(x * y, kernel, padding=padding) - mu_xy

        c1 = (0.01 * self.data_range) ** 2
        c2 = (0.03 * self.data_range) ** 2
        numerator = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
        denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
        ssim_map = numerator / (denominator + self.eps)
        return 1.0 - ssim_map.mean()


class CompositePhysicsLoss(nn.Module):
    """Composite loss for physics-informed Step2 training.

    The forward method intentionally returns ``(total_loss, loss_dict)`` to fit
    common PyTorch training loops:

        loss, loss_dict = criterion(sino_pred, sino_clean, mu)
    """

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 0.1,
        data_loss_type: Literal["mse", "l1"] = "mse",
        physics_loss_type: Literal["mse", "l1", "ssim", "mse_ssim"] = "mse",
        physics_metric: Optional[Literal["mse", "l1", "ssim", "mse_ssim"]] = None,
        image_size: int = 128,
        detector_count: int = 200,
        angle_count: int = 100,
        angles: Optional[torch.Tensor] = None,
        apply_ramp_filter: bool = True,
        normalize_fbp_output: bool = True,
        normalize_mu: bool = True,
        geometry: Literal["legacy", "angles_only", "aligned"] = "aligned",
    ) -> None:
        super().__init__()
        if physics_metric is not None:
            physics_loss_type = physics_metric

        self.alpha = alpha
        self.beta = beta
        self.data_loss_type = data_loss_type
        self.physics_loss_type = physics_loss_type
        self.normalize_mu = normalize_mu

        if data_loss_type == "mse":
            self.data_loss_fn = nn.MSELoss()
        elif data_loss_type == "l1":
            self.data_loss_fn = nn.L1Loss()
        else:
            raise ValueError(f"Unsupported data_loss_type: {data_loss_type}")

        self.fbp = DifferentiableFBP(
            image_size=image_size,
            detector_count=detector_count,
            angle_count=angle_count,
            angles=angles,
            apply_ramp_filter=apply_ramp_filter,
            normalize_output=normalize_fbp_output,
            geometry=geometry,
        )
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()
        self.ssim = SSIMLoss(data_range=1.0)

    @staticmethod
    def _minmax_normalize_per_sample(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        batch_size = x.shape[0]
        flat = x.reshape(batch_size, -1)
        x_min = flat.min(dim=1).values.view(batch_size, 1, 1, 1)
        x_max = flat.max(dim=1).values.view(batch_size, 1, 1, 1)
        return (x - x_min) / (x_max - x_min + eps)

    def compute_physics_loss(self, img_pred: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        if self.normalize_mu:
            mu = self._minmax_normalize_per_sample(mu)

        if img_pred.shape != mu.shape:
            raise ValueError(
                "FBP output and mu must have same shape. "
                f"Got img_pred={tuple(img_pred.shape)}, mu={tuple(mu.shape)}"
            )

        if self.physics_loss_type == "mse":
            return self.mse(img_pred, mu)
        if self.physics_loss_type == "l1":
            return self.l1(img_pred, mu)
        if self.physics_loss_type == "ssim":
            return self.ssim(img_pred, mu)
        if self.physics_loss_type == "mse_ssim":
            return self.mse(img_pred, mu) + 0.1 * self.ssim(img_pred, mu)
        raise ValueError(f"Unsupported physics_loss_type: {self.physics_loss_type}")

    def forward(
        self,
        sino_pred: torch.Tensor,
        sino_clean: torch.Tensor,
        mu: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if sino_pred.shape != sino_clean.shape:
            raise ValueError(
                "sino_pred and sino_clean must have same shape. "
                f"Got {tuple(sino_pred.shape)} and {tuple(sino_clean.shape)}"
            )
        if sino_pred.ndim != 4:
            raise ValueError(f"Expected sino shape (B, 1, D, A), got {tuple(sino_pred.shape)}")
        if mu.ndim != 4:
            raise ValueError(f"Expected mu shape (B, 1, H, W), got {tuple(mu.shape)}")

        data_loss = self.data_loss_fn(sino_pred, sino_clean)
        img_pred = self.fbp(sino_pred)
        physics_loss = self.compute_physics_loss(img_pred, mu)
        total_loss = self.alpha * data_loss + self.beta * physics_loss

        loss_dict = {
            "data_loss": data_loss.detach(),
            "physics_loss": physics_loss.detach(),
            "weighted_data_loss": (self.alpha * data_loss).detach(),
            "weighted_physics_loss": (self.beta * physics_loss).detach(),
            "img_pred": img_pred.detach(),
        }
        return total_loss, loss_dict
