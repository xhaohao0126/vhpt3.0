"""Shared paths and naming helpers for Step2 scripts."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_INPUT_GLOB = "output/CGO_sinograms/*.mat"
DEFAULT_MODEL_DIR = "experiments/results/models/my_model_v2"
DEFAULT_OUTPUT_DIR = "experiments/results/runs/deblurred_sinograms/my_model_v2"
DEFAULT_BACKUP_DIR = "experiments/results/runs/backups/my_model_v2"
DEFAULT_TRAINING_DATA_ROOT = "output/training_data_v2"
DEFAULT_BATCH_SIZE = 16
DEFAULT_EPOCHS = 80
DEFAULT_VAL_SPLIT = 0.15
DEFAULT_LR = 1e-3
DEFAULT_SEED = 42


@dataclass(frozen=True)
class DeblurPaths:
    input_glob: str = DEFAULT_INPUT_GLOB
    model_dir: str = DEFAULT_MODEL_DIR
    output_dir: str = DEFAULT_OUTPUT_DIR


@dataclass(frozen=True)
class TrainPaths:
    data_root: str = DEFAULT_TRAINING_DATA_ROOT
    model_dir: str = DEFAULT_MODEL_DIR
    backup_dir: str = DEFAULT_BACKUP_DIR


def deblurred_stem(source_path: str) -> str:
    """Return the canonical Step2 output stem for a source `.mat` file."""
    base = source_path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    return base[:-4] if base.endswith(".mat") else base
