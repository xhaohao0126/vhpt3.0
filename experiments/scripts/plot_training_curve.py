#!/usr/bin/env python3
"""Plot training and validation curves from training logs.

The script prefers ``training_log.json`` if it contains full history, and falls
back to parsing the console training log at ``output/training_v2_log.txt``.
It writes a PNG curve image next to the model directory.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot training curve from training_log.json")
    parser.add_argument(
        "--model-dir",
        default="experiments/results/models/my_model_v2",
        help="Directory containing training_log.json",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output PNG path. Defaults to <model-dir>/training_curve.png",
    )
    return parser.parse_args()


def parse_console_log(log_text: str):
    epochs = []
    train_losses = []
    val_losses = []

    pattern = re.compile(
        r"Epoch\s+(\d+)/\d+.*?"
        r"-\s+loss:\s+([0-9.e+-]+)\s+-\s+val_loss:\s+([0-9.e+-]+)",
        re.S,
    )
    for epoch, train, val in pattern.findall(log_text):
        epochs.append(int(epoch))
        train_losses.append(float(train))
        val_losses.append(float(val))

    return epochs, train_losses, val_losses


def main() -> None:
    args = parse_args()
    model_dir = Path(args.model_dir)
    log_path = model_dir / "training_log.json"
    console_log_path = Path("output/training_v2_log.txt")

    loss = None
    val_loss = None

    if log_path.exists():
        with log_path.open("r", encoding="utf-8") as f:
            log = json.load(f)
        loss = log.get("loss_history")
        val_loss = log.get("val_loss_history")

    if loss is None or val_loss is None:
        if not console_log_path.exists():
            raise FileNotFoundError(f"No usable log found at {log_path} or {console_log_path}")
        text = console_log_path.read_text(encoding="utf-8", errors="ignore")
        epochs, loss, val_loss = parse_console_log(text)
        if not loss or not val_loss:
            raise ValueError("Could not parse training history from console log")
    else:
        epochs = list(range(1, len(loss) + 1))

    out_path = Path(args.output) if args.output else (model_dir / "training_curve.png")

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    ax.plot(epochs, loss, label="Train Loss", color="#2563eb", linewidth=2)
    ax.plot(epochs, val_loss, label="Val Loss", color="#dc2626", linewidth=2)
    ax.set_title("Training Curve")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_xlim(min(epochs), max(epochs))
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved training curve to {out_path}")


if __name__ == "__main__":
    main()
