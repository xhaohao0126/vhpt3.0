"""Shared sinogram preprocessing for Step2 train/inference."""

from __future__ import annotations

import glob
import os
from typing import Optional, Tuple

import cv2
import numpy as np
import scipy.io

NN_WIDTH = 100
NN_HEIGHT = 200


def normalize_matrix(matrix: np.ndarray) -> Tuple[np.ndarray, float, float]:
    matrix = np.asarray(matrix, dtype=np.float64)
    min_val = float(np.amin(matrix))
    max_val = float(np.amax(matrix))
    if max_val - min_val < 1e-12:
        return np.zeros_like(matrix), min_val, max_val
    return (matrix - min_val) / (max_val - min_val), min_val, max_val


def denormalize_matrix(matrix: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
    return matrix * (max_val - min_val) + min_val


def resize_sinogram(matrix: np.ndarray) -> np.ndarray:
    return cv2.resize(np.real(matrix), dsize=(NN_WIDTH, NN_HEIGHT), interpolation=cv2.INTER_CUBIC)


def preprocess_sinogram(
    matrix: np.ndarray,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
) -> Tuple[np.ndarray, float, float]:
    if min_val is None or max_val is None:
        matrix, min_val, max_val = normalize_matrix(matrix)
    else:
        matrix = (np.asarray(matrix, dtype=np.float64) - min_val) / (max_val - min_val + 1e-12)
    matrix = resize_sinogram(matrix)
    return matrix, min_val, max_val


def to_model_input(batch: np.ndarray) -> np.ndarray:
    batch = np.asarray(batch, dtype=np.float64)
    if batch.ndim == 3:
        batch = batch[..., np.newaxis]
    return batch


def load_training_pairs(data_root: str = "output/training_data_v2") -> Tuple[np.ndarray, np.ndarray, list]:
    blur_paths = sorted(glob.glob(os.path.join(data_root, "phantom_*", "sinogram_blur.mat")))
    x_list, y_list, names = [], [], []

    for blur_path in blur_paths:
        phantom_dir = os.path.dirname(blur_path)
        clean_path = os.path.join(phantom_dir, "sinogram_clean.mat")
        if not os.path.exists(clean_path):
            continue

        blur = scipy.io.loadmat(blur_path)["sinogram_blur"]
        clean = scipy.io.loadmat(clean_path)["sinogram_clean"]

        # Joint min-max so X and Y share the same normalized range
        pair_min = float(min(np.min(blur), np.min(clean)))
        pair_max = float(max(np.max(blur), np.max(clean)))

        x_norm, _, _ = preprocess_sinogram(blur, pair_min, pair_max)
        y_norm, _, _ = preprocess_sinogram(clean, pair_min, pair_max)

        x_list.append(x_norm)
        y_list.append(y_norm)
        names.append(os.path.basename(phantom_dir))

    if not x_list:
        raise FileNotFoundError(f"No training pairs found under {data_root}")

    return np.array(x_list), np.array(y_list), names
