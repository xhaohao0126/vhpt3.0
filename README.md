# VHPT with TV Reconstruction: a Software Package for Regularized Virtual Hybrid Parallel-Beam Tomography

### 硕士论文与实验进展

[论文工作稿](硕士论文/论文.md) · [实验路线与进度](硕士论文/实验行动路线.md) · [连续低频调控](experiments/results/alpha_val_v1/README.md) · [三种子复核、独立验证及跨算子结果](experiments/results/alpha_follow_v1/README.md)

仓库保留实验协议、模型权重、评分表、图表和留出体模。已保存的统计结果可直接查看。完整重跑请使用独立副本，按阶段报告重新生成分布偏移样本、MATLAB TV 中间输入输出及水槽重建缓存。历史冻结协议记录了运行时的本机路径，异机复算请在副本中重新生成协议。

### Creators

Copyright (c) 2024 Melody Alsaker, Siiri Rautio, Samuli Siltanen

Some subroutines use code authored by other individuals. Whenever possible, appropriate credit has been given within the relevant files.

### Citation information

DOI: 10.5281/zenodo.12581354

Example citation:
Alsaker, M., Rautio, S., & Siltanen, S. (2024). VHPT with TV reconstruction: a software package for regularized virtual hybrid parallel-beam tomography (v1.0). Zenodo. https://doi.org/10.5281/zenodo.12581354

### General information

This code was used to produce the results in "Computed tomography without X-rays: parallel-beam imaging from nonlinear current flows" by Melody Alsaker*<sup>1</sup>, Siiri Rautio<sup>2</sup>, Fernando Moura<sup>3</sup>, Juan Pablo Agnelli<sup>4</sup>, Rashmi Murthy<sup>5</sup>, Matti Lassas<sup>2</sup>, Jennifer L. Mueller<sup>6</sup>, Samuli Siltanen<sup>2</sup>.

1. Department of Mathematics, Gonzaga University, Spokane, WA 99258, USA
2. Department of Mathematics and Statistics, University of Helsinki, Helsinki, Finland
3. Engineering, Modeling and Applied Social Sciences Center, Federal University of ABC, São Paulo, Brazil
4. FaMAF, National University of Córdoba, Córdoba, Argentina and CIEM, National Scientific and Technical Research Council (CONICET), Argentina
5. Department of Mathematics, Bangalore University, India
6. Department of Mathematics & School of Biomedical Engineering, Colorado State University, Fort Collins, CO 80521, USA

*Corresponding author. Email: alsaker@gonzaga.edu

### Data

The EIT data for the 3 targets used in the paper, along with the calibration set (collected on a tank filled with homogeneous saline) and the set corresponding to numerically simulated data on a homogeneous domain are included in the directory labeled DATA:
- Data_S1: Target I
- Data_S2: Target II
- Data_S3: Target III
- Data_S4_clb: Calibration data (homogeneous tank)
- Data_S5_cem: CEM simulated data (homogeneous domain)

### How to run the code

1. Run the MATLAB file `Step1_runthis.m`. The first time you run the code it will generate an output directory if the option to save is selected. This file reads in EIT data and outputs a `.mat` file containing the blurry sinogram, which is the input for the neural network in Step 2.

2. Run the Python file `Step2_runthis.py` to deblur the sinogram which was output in Step 1. The deblurred sinogram is saved as a `.mat` file in the output directory. The proper use of these files requires the following dependencies: Python `3.10`, `tensorflow 2.11.0`, `scipy 1.10.0`, `opencv-python 4.7.0.68`, `numpy 1.24.2`.

3. Finally, run the file `Step3_runthis.m` to reconstruct a conductivity image from the deblurred sinogram using Total Variation regularization. The final reconstruction is saved to `output/reconsructions`.

## Step 2 dataset generation and validation

The Step 2 dataset generation script is located at `code/step2/generate_dataset.py`. It writes `.mat` files with three core keys:

- `mu`: ground-truth physical image
- `sino_clean`: clean sinogram
- `sino_blur`: degraded / blurred sinogram

### 1. Run the smoke overfit test with 5 samples

Use this command to quickly verify that the data pipeline and a tiny model can overfit a very small dataset. The smoke check requires the final MSE to be below `2e-3`.

```bash
python code/step2/generate_dataset.py --output-dir output/phase1_smoke --smoke-overfit --skip-full --smoke-epochs 250
```

If `make` is available, the equivalent target is:

```bash
make smoke
```

### 2. Generate the full fixed-split dataset

This command first runs the smoke overfit check and then generates the fixed split:

```bash
python code/step2/generate_dataset.py --output-dir output/phase1_dataset --smoke-overfit
```

Equivalent `make` target:

```bash
make dataset
```

The generated dataset contains:

```text
output/phase1_dataset/
  train/      800 samples
  val/        100 samples
  test_ID/    100 samples
  test_OOD/    50 samples
  manifest.json
```

### 3. Generate OOD cases with public shape sources

Place public shape images under `data/public_shapes`, then run:

```bash
python code/step2/generate_dataset.py --output-dir output/phase1_dataset --public-dir data/public_shapes --smoke-overfit
```

Equivalent `make` target:

```bash
make dataset-public
```

If no supported public images are found, the script falls back to procedurally generated extreme OOD geometries.

## Step 2 physics-informed PyTorch training

Phase 2 adds a PyTorch composite loss module at `code/physics/torch_fbp_loss.py`. The loss combines sinogram-domain supervision with a differentiable FBP-to-ground-truth term:

```text
total_loss = alpha * data_loss(sino_pred, sino_clean)
           + beta  * physics_loss(FBP(sino_pred), mu)
```

The module provides:

- `DifferentiableFBP`: a differentiable FBP-like reconstruction proxy based on `torch.nn.functional.grid_sample`
- `SSIMLoss`: single-channel differentiable SSIM loss
- `CompositePhysicsLoss`: weighted data + physics loss for Step 2 training

A PyTorch training/sanity script is available at `code/step2/train_step2_torch.py`. It reads the Phase 1 `.mat` format and expects tensors in the following layouts:

```text
sino_blur:  (B, 1, 200, 100)
sino_clean: (B, 1, 200, 100)
mu:         (B, 1, 128, 128)
```

### Run a tiny physics-informed training sanity check

The following command uses the tiny generated split and verifies that the PyTorch training loop, differentiable FBP branch, and composite loss can run end-to-end:

```bash
python code/step2/train_step2_torch.py --data-root output/phase1_dataset_tiny --output-dir experiments/results/step2_torch_smoke --smoke-overfit --epochs 3 --batch-size 2 --base-channels 4 --beta 0.01 --physics-metric mse
```

Expected output includes a shape check and decreasing total/data losses, for example:

```text
Shape check:
  sino_blur  (2, 1, 200, 100)
  sino_clean (2, 1, 200, 100)
  mu         (2, 1, 128, 128)
Epoch 001/3 ...
```

For initial experiments, keep `alpha=1.0` and start with a small physics weight such as `beta=0.01`. Then sweep `beta` over `0.0`, `0.01`, `0.05`, and `0.1` to compare pure data supervision against physics-informed optimization.
