#!/usr/bin/env python3
"""Quick v2 training review figures."""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from tensorflow.keras import models

from Step2_dataset import load_training_pairs, to_model_input

OUT = "output/evaluation/training_review_v2"
os.makedirs(OUT, exist_ok=True)

my = models.load_model("Step2_models/my_model_v2")
auth = models.load_model("Step2_models/model_140224")

# 1) Training domain samples
x, y, names = load_training_pairs("output/training_data_v2")
x = to_model_input(x)
y = to_model_input(y)
idxs = [0, 50, 150, 250, 400]
fig, ax = plt.subplots(len(idxs), 4, figsize=(14, 2.8 * len(idxs)))
for r, i in enumerate(idxs):
    pred = my.predict(x[i:i+1], verbose=0)[0, :, :, 0]
    imgs = [x[i, :, :, 0], y[i, :, :, 0], pred, np.abs(pred - y[i, :, :, 0])]
    titles = [f"Blur {names[i]}", "Clean", "my_model_v2", "|Error|"]
    for c in range(4):
        ax[r, c].imshow(imgs[c], cmap="gray" if c < 3 else "hot", aspect="auto")
        ax[r, c].set_title(titles[c], fontsize=8)
        ax[r, c].axis("off")
fig.suptitle("Training domain v2 (500 phantoms, improved simulation)")
fig.tight_layout()
fig.savefig(f"{OUT}/01_training_domain_v2.png", dpi=150)
plt.close(fig)

# 2) Real data sinograms
targets = ["Data_S1", "Data_S2", "Data_S3"]
fig, ax = plt.subplots(3, 4, figsize=(14, 9))
for r, t in enumerate(targets):
    stem = f"{t}_tauMAX6_Nang100_tpseudoMAX3"
    blur = scipy.io.loadmat(f"output/CGO_sinograms/{stem}.mat")["sinogram"]
    auth_d = scipy.io.loadmat(f"output/deblurred_sinograms/{stem}_deblurred_sinogram.mat")["deblurred_sinogram"]
    mine = scipy.io.loadmat(f"output/deblurred_sinograms/my_model_v2/{stem}_deblurred_sinogram.mat")["deblurred_sinogram"]
    for c, (img, title) in enumerate([
        (blur, "Step1 blur"), (auth_d, "author"), (mine, "my_model_v2"), (mine - auth_d, "v2 - author")
    ]):
        ax[r, c].imshow(img, cmap="gray" if c < 3 else "RdBu_r", aspect="auto")
        ax[r, c].set_title(f"{t}\n{title}", fontsize=9)
        ax[r, c].axis("off")
fig.suptitle("Real EIT sinograms after deblurring")
fig.tight_layout()
fig.savefig(f"{OUT}/02_real_data_v2.png", dpi=150)
plt.close(fig)

print(f"Saved review figures to {OUT}/")
