#!/usr/bin/env python3
"""Train VHPT sinogram deblurring U-Net."""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from tensorflow.keras.callbacks import BackupAndRestore, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from Step2_dataset import load_training_pairs, to_model_input
from Step2_model import build_unet
from Step2_paths import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    DEFAULT_SEED,
    DEFAULT_VAL_SPLIT,
    TrainPaths,
)


def parse_args():
    defaults = TrainPaths()
    parser = argparse.ArgumentParser(description="Train VHPT deblurring network")
    parser.add_argument("--data-root", default=defaults.data_root)
    parser.add_argument("--model-dir", default=defaults.model_dir)
    parser.add_argument("--backup-dir", default=defaults.backup_dir)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--val-split", type=float, default=DEFAULT_VAL_SPLIT)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--mode", choices=["full", "overfit"], default="full")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    np.random.seed(args.seed)

    x_all, y_all, names = load_training_pairs(args.data_root)
    x_all = to_model_input(x_all)
    y_all = to_model_input(y_all)

    if args.mode == "overfit":
        x_all = x_all[:1]
        y_all = y_all[:1]

    n = x_all.shape[0]
    idx = np.random.permutation(n)
    n_val = max(1, int(n * args.val_split)) if args.mode == "full" else 0
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]

    x_train, y_train = x_all[train_idx], y_all[train_idx]
    validation = (x_all[val_idx], y_all[val_idx]) if n_val > 0 else None

    print(f"Samples: {n}, train: {x_train.shape[0]}, val: {n_val}")
    print(f"Data root: {args.data_root}")
    print(f"Model dir: {args.model_dir}")

    model = build_unet()
    model.compile(optimizer=Adam(learning_rate=args.lr), loss="mse")
    model.summary()

    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.backup_dir, exist_ok=True)
    callbacks = [
        BackupAndRestore(backup_dir=args.backup_dir),
        ModelCheckpoint(
            filepath=os.path.join(args.model_dir, "best.keras"),
            monitor="val_loss" if validation else "loss",
            save_best_only=True,
            save_weights_only=False,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss" if validation else "loss",
            patience=12,
            restore_best_weights=True,
        ),
        ReduceLROnPlateau(
            monitor="val_loss" if validation else "loss",
            factor=0.5,
            patience=4,
            min_lr=1e-6,
        ),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=validation,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    model.save(args.model_dir)

    log = {
        "epochs_run": len(history.history["loss"]),
        "final_loss": float(history.history["loss"][-1]),
        "final_val_loss": float(history.history["val_loss"][-1]) if validation else None,
        "loss_history": [float(v) for v in history.history["loss"]],
        "val_loss_history": [float(v) for v in history.history["val_loss"]] if validation else None,
        "data_root": args.data_root,
        "n_train": int(x_train.shape[0]),
        "n_val": int(n_val),
        "names": names,
    }
    with open(os.path.join(args.model_dir, "training_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    print(f"Training complete. loss={log['final_loss']:.6f}, val_loss={log['final_val_loss']}")


if __name__ == "__main__":
    main()
