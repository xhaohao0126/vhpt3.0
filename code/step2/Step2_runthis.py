#!/usr/bin/env python3
"""Deblur CGO sinograms using trained U-Net (Step2 nn flow)."""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import scipy.io
from scipy.io import savemat
from tensorflow.keras import models

from Step2_dataset import denormalize_matrix, preprocess_sinogram, to_model_input
from Step2_paths import DeblurPaths, deblurred_stem


def parse_args():
    defaults = DeblurPaths()
    parser = argparse.ArgumentParser(description="VHPT Step2 NN deblurring")
    parser.add_argument("--input-glob", default=defaults.input_glob)
    parser.add_argument("--model", default=defaults.model_dir)
    parser.add_argument("--output-dir", default=defaults.output_dir)
    parser.add_argument("--denormalize", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    files = sorted(glob.glob(args.input_glob))
    if not files:
        raise FileNotFoundError(f"No input files match {args.input_glob}")

    autoencoder = models.load_model(args.model)
    os.makedirs(args.output_dir, exist_ok=True)

    for fpath in files:
        print(fpath)
        matrix = scipy.io.loadmat(fpath)["sinogram"]
        x_norm, min_in, max_in = preprocess_sinogram(matrix)
        x_batch = to_model_input(x_norm[np.newaxis, ...])
        pred = autoencoder.predict(x_batch, verbose=0)[0, :, :, 0]
        pred_save = denormalize_matrix(pred, min_in, max_in) if args.denormalize else pred

        stem = deblurred_stem(fpath)
        out_mat = os.path.join(args.output_dir, f"{stem}_deblurred_sinogram.mat")
        meta = {"min_input": min_in, "max_input": max_in, "source_file": fpath, "model": args.model}
        savemat(out_mat, {"deblurred_sinogram": pred_save, "meta": meta})
        print(f"  -> {out_mat}")


if __name__ == "__main__":
    main()
