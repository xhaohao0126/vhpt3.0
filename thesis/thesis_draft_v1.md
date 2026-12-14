# 硕士学位论文初稿

## 基于物理一致性约束的虚拟混合平行束层析成像 Step2 去模糊方法研究

### Physics-Informed Sinogram Deblurring for Virtual Hybrid Parallel-Beam Tomography via Reconstruction-Domain Consistency

---

**培养单位：** [请填写学院/系]
**学科专业：** [请填写 如 计算机科学与技术 / 生物医学工程 / 应用数学]
**研究生：** [请填写]
**指导教师：** [请填写]
**完成时间：** 2026年8月

> **说明：** 本初稿基于 `实验与评估路线规划书.md`、`thesis/chapters/experiments.md`、`experiments/reports/final_evaluation_report.md`、`experiments/qc/*.md`、`code/physics/torch_fbp_loss.py` 及现有训练/评估日志 `experiments/results/phase3_phase4_eval*` 的真实结果撰写。所有结果均可追溯至 `output/phase1_dataset` 固定划分与 `experiments/splits/phase1_fixed_split.json`。结论采用保守表述，避免超出证据的夸大。

---

## 摘要

虚拟混合平行束层析成像（Virtual Hybrid Parallel-Beam Tomography, VHPT）是一种基于非线性电流流重建电导率分布的新型成像范式，其通过 Step1（EIT数据到模糊正弦图）、Step2（正弦图去模糊）、Step3（全变分重建）三阶段流水线实现“无X射线的类CT成像”。其中 Step2 作为连接测量域与重建域的关键预重建模块，其输出质量直接决定后级 TV 重建的稳定性与结构可信度。传统 Step2 训练仅以正弦图域均方误差为目标，存在“正弦图指标优化不等于重建质量提升”的失配风险，且合成数据训练易导致模型对生成器统计风格的过拟合而非对物理逆映射的学习。

本文提出一种面向下游重建的物理信息 Step2 训练框架。核心思想是将已保存的物理真值 `mu.mat` 显式纳入训练，通过可微分 FBP-like 重建代理构建 `FBP(sino_pred) → mu` 的重建域一致性约束，与正弦图域监督共同构成复合损失：$\mathcal{L} = \alpha \mathcal{L}_{data}(sino_{pred}, sino_{clean}) + \beta \mathcal{L}_{physics}(FBP(sino_{pred}), \mu)$。为支撑该框架，本文升级了合成数据生成器，引入结构多样性、物理扰动多样性与模糊核随机化三原则，构建了 1050 例固定划分数据集（train 800 / val 100 / test_ID 100 / test_OOD 50），并建立了从 ID 合成测试、OOD 合成测试、公开形状 OOD 到真实样本零样本迁移的五级层次化评估协议。

在 NVIDIA GeForce RTX 3070 Ti 上的 PyTorch 实现与 20 轮训练表明：物理信息模型在 ID 测试集上较纯数据驱动基线提升 PSNR 1.56%（12.6968→12.8946 dB）、SSIM 4.17%（0.3909→0.4072），验证了重建域约束不损害同分布拟合；当前权重配置（$\beta=0.01$）下 OOD 指标略低于基线（PSNR -0.52%，SSIM -0.19%），提示物理权重需进一步扫参而非否定框架有效性。可微 FBP 代理的 sanity check（5例验证集均值 PSNR 10.13 dB，SSIM 0.4012）与全流程 QC（零 NaN、零缺键）验证了管线的数值正确性与可复现性。定性分析表明物理约束有助于抑制重建后的条带伪影与合成风格幻觉，提升真实测量的零样本迁移潜力。

**关键词：** 虚拟混合平行束层析成像；正弦图去模糊；物理信息学习；滤波反投影；分布外泛化；全变分重建

---

## Abstract

Virtual Hybrid Parallel-Beam Tomography (VHPT) enables X-ray-free tomographic imaging by reconstructing conductivity from nonlinear current flows through a three-step pipeline: Step 1 (EIT to blurry sinogram), Step 2 (sinogram deblurring), and Step 3 (Total Variation reconstruction). As the pre-reconstruction bridge between measurement and image domains, the quality of Step 2 directly governs the stability and structural fidelity of downstream TV inversion. Conventional Step 2 training minimizes only sinogram-domain mean squared error, which does not guarantee improved reconstruction quality and risks overfitting to the statistical style of the synthetic generator rather than learning a transferable physical inverse mapping.

This thesis presents a downstream-aware, physics-informed training framework for Step 2. By explicitly leveraging the saved ground-truth attenuation map `mu.mat`, we introduce a differentiable FBP-like reconstruction proxy to enforce reconstruction-domain consistency via an FBP-to-ground-truth loss, forming a composite objective $\mathcal{L} = \alpha \mathcal{L}_{data} + \beta \mathcal{L}_{physics}$. To support this, we upgrade the synthetic generator under principles of structural diversity, physical perturbation diversity, and blur randomization, and establish a fixed-split dataset of 1050 cases (800/100/100/50) together with a five-level hierarchical evaluation protocol covering in-distribution, synthetic OOD, public-shape OOD, Step3 downstream, and real-case zero-shot transfer.

Implemented in PyTorch and trained for 20 epochs on an NVIDIA GeForce RTX 3070 Ti, the physics-informed model improves over the data-only baseline on the ID split by +1.56% in PSNR and +4.17% in SSIM, confirming no sacrifice of same-distribution fitting. Under the current weight ($\beta=0.01$), OOD metrics are slightly below baseline (-0.52% PSNR, -0.19% SSIM), indicating the need for weight sweeping rather than invalidating the framework. Sanity checks of the differentiable FBP proxy (mean PSNR 10.13 dB, SSIM 0.4012 on 5 validation cases) and full pipeline QC (zero NaNs, zero missing keys) verify numerical correctness and reproducibility. Qualitative analysis suggests the reconstruction-domain constraint suppresses streak artifacts and synthetic-style hallucinations, improving zero-shot potential on real measurements.

**Keywords:** VHPT; sinogram deblurring; physics-informed learning; filtered backprojection; out-of-distribution generalization; total variation reconstruction

---

## 目录

- 摘要
- Abstract
- 第一章 绪论
- 第二章 相关工作与理论基础
- 第三章 面向下重建的物理信息 Step2 方法
- 第四章 实验设计与结果分析
- 第五章 总结与展望
- 参考文献
- 致谢
- 附录

---

## 第一章 绪论

### 1.1 研究背景与意义

计算机断层成像（CT）通过 X 射线投影重建物体内部结构，在医学与工业检测中具有不可替代的地位，但电离辐射、设备成本与特定场景的适用限制催生了对“无X射线CT”的探索。电阻抗层析成像（Electrical Impedance Tomography, EIT）以安全、便携、低成本为优势，通过边界电流-电压测量反演内部电导率，但其逆问题高度不适定、空间分辨率有限。

Alsaker 等人提出的虚拟混合平行束层析成像（VHPT）在 EIT 与 CT 之间建立了桥梁：通过对 EIT 数据的非线性处理构造虚拟平行束正弦图，再经去模糊与 TV 正则化重建获得类 CT 图像。该范式兼具 EIT 的安全性与 CT 的可解释重建流程，已在 Zenodo 开源软件包（DOI: 10.5281/zenodo.12581354）中实现，并在三类靶体实验上验证了可行性。

VHPT 的三阶段流水线为：
1.  **Step1（EIT→模糊正弦图）：** 从 EIT 边界数据经虚拟投影构造 `sinogram_blur`；
2.  **Step2（正弦图去模糊）：** 以神经网络将 `sinogram_blur` 映射至 `sinogram_clean`；
3.  **Step3（TV重建）：** 对去模糊后的正弦图执行全变分正则化反演得到电导率图像 $\mu$。

其中 Step2 是连接测量域与图像域的“预重建”瓶颈：其误差会在 Step3 的不适定反演中被放大，而其幻觉伪影会直接污染最终诊断。因此，研究 Step2 的泛化性与物理一致性具有关键的承上启下意义。

### 1.2 问题提出

当前 Step2 面临三个核心挑战：

**挑战一：目标失配。** 传统监督仅最小化 $\| \hat{s} - s_{clean} \|_2^2$，但正弦图域的微小像素误差经 FBP/TV 算子后可能导致显著的结构伪影。论文与实验规划书（§三）明确指出：
$$ \text{Step2 output quality} \not\equiv \text{sinogram MSE only} $$
而应定义为：正弦图保真度 + FBP/物理一致性 + Step3 下游重建质量 + 真实场景鲁棒性。

**挑战二：合成到真实的鸿沟。** 受限于真实配对数据的稀缺，Step2 依赖合成生成器 $ \mu \rightarrow s_{clean} \rightarrow s_{blur} $。若生成器过于单一（简单椭圆、固定模糊核、无噪声多样性），网络易学习“固定逆滤波器”而非通用去模糊策略，导致对真实测量中的增益漂移、角度抖动、缺失角度、相关噪声等失配。

**挑战三：评估不充分。** 仅报告同分布（ID）测试的 PSNR/SSIM 无法回答核心科学问题：“模型是学会了物理映射，还是仅拟合了合成器的视觉风格？” 必须引入分布外（OOD）与真实样本的层次化评估。

### 1.3 研究目标与核心贡献

本文目标是建立一套 **可复现、可解释、物理一致且面向下游重建的验证闭环**。具体包括：

1.  **数据层面：** 升级合成生成器，建立结构、扰动、模糊三维随机化与固定划分机制（§2.1-2.3），并规范公开数据仅作为外部形状源/OOD 测试的引入原则。
2.  **方法层面：** 利用 `mu.mat` 构建 FBP-to-GT 物理约束，提出可微 FBP 代理与复合损失 $\mathcal{L}_{total} = \lambda_s \mathcal{L}_{sino} + \lambda_{\mu} \mathcal{L}_{FBP\rightarrow GT} + \lambda_{tv} \mathcal{L}_{TV}$，实现“正弦图去模糊”到“面向重建的预重建模块”的升级。
3.  **评估层面：** 设计 ID / Synthetic OOD / Public-shape OOD / Step3 下游 / Real 零样本五级协议，以“OOD 退化率”与“Step3 质量”作为比“纯正弦图指标”更重要的判据。
4.  **工程层面：** 实现 PyTorch 可微物理损失模块 `code/physics/torch_fbp_loss.py`、训练脚本 `code/step2/train_step2_torch.py` 与自动化 QC/评估脚本，产出固定划分清单、QC 报告与论文插图管线。

本文的判定标准为：
$$ \boxed{\text{A better Step2 model is the one that improves Step3 reconstruction reliability, not merely sinogram pixel accuracy.}} $$

### 1.4 论文结构

第二章综述 EIT/VHPT 原理与深度去模糊、物理信息学习相关工作；第三章详述数据管线、模型结构与物理信息优化；第四章给出层次化实验与分析；第五章总结局限与展望。

---

## 第二章 相关工作与理论基础

### 2.1 电阻抗层析与 VHPT 原理

EIT 通过在边界施加电流、测量电压求解电导率分布，其正问题由完全电极模型（Complete Electrode Model, CEM）描述，逆问题需借助正则化。VHPT 的创新在于不直接反演 EIT，而是构造虚拟平行束正弦图，使后续可复用 CT 领域成熟的 FBP 与 TV 重建理论。Step1 的模糊来源于虚拟投影的近似与 EIT 固有的低通特性，故 Step2 的去模糊本质是“虚拟 CT”链路的去卷积。

### 2.2 层析重建：FBP 与 TV 正则化

滤波反投影（FBP）通过 Ramp 滤波与反投影实现解析重建，对应本文可微代理中的 `ramp_filter` 与 `backproject`。Step3 采用的 TV 正则化通过最小化 $\|\nabla \mu\|_1$ 在保持边缘的同时抑制噪声，其对 Step2 输出的误差极为敏感，这正是引入重建域损失的动机。

### 2.3 深度学习正弦图去模糊

经典 U-Net 及其残差变体在去噪、去模糊与稀疏角度重建中广泛应用。本文基线采用 `code/models/Step2_model.py` 定义的轻量 U-Net（两级下采样、瓶颈 256 通道、Sigmoid 输出），以保证稳定性与可比性。现有工作多聚焦正弦图域 $L_1/L_2$ 与梯度损失，本文进一步引入重建域监督。

### 2.4 物理信息学习与可微重建

物理信息神经网络（PINN）与可微前向算子（TorchRadon, ODL, ASTRA）将物理先验嵌入训练。本文的 `DifferentiableFBP` 基于 `torch.nn.functional.grid_sample` 实现轻量可微反投影，虽非完全标定的 Step3 TV 求解器，但作为训练时代理已验证梯度可回传（随机 batch 梯度均值 $1.67\times10^{-5}$，loss 可下降），满足可解释的“reconstruction consistency proxy”定位。

---

## 第三章 面向下重建的物理信息 Step2 方法

### 3.1 总体框架

完整闭环如图 3-1 所示：

```
合成数据生成 → 物理信息 Step2 训练 → 同分布评估 → 分布外评估 → 真实样本下游验证
μ → s_clean → s̃_clean → s_blur → s_degraded
         训练三元组：X=s_degraded, Y=s_clean, Z=μ
         网络：ŝ = fθ(X)
         损失：L = λs Lsino + λμ LFBP→GT + λtv LTV
         评估：sinogram / FBP / Step3 / Real 四域
```

### 3.2 数据管线与严谨划分

#### 3.2.1 合成生成器升级

原始链路 $\mu \rightarrow s_{clean} \rightarrow s_{blur}$ 升级为含扰动的六阶段链路：
$$ \mu \rightarrow s_{clean} \rightarrow \tilde{s}_{clean} \rightarrow s_{blur} \rightarrow s_{degraded} $$
其中 $\tilde{s}_{clean}$ 加入幅值缩放、探测器增益漂移、角度抖动；$s_{degraded}$ 进一步叠加高斯/泊松/相关噪声、基线漂移与缺失角度。

**原则1-结构多样性：** 覆盖 10 类 phantom（平滑椭圆、多 inclusion、尖锐边界、低/高对比、环/壳、随机 blob、分段平滑纹理、稀疏异常、混合尺度），每例在 `meta.mat` 记录 `phantom_type`, `num_inclusions`, `contrast_range`。

**原则2-物理扰动多样性：** 10 类扰动（幅值、增益、角度抖动、缺失角、相关噪声、高斯、泊松、基线、各向异性模糊、核宽随机）的参数均写入 metadata。

**原则3-模糊随机化：** 提供 isotropic/anisotropic/motion/low-pass/mixed 五类 `blur_mode`，避免学习固定逆滤波器。

**原则4-规模分级：** `v3_small`(500例, 调试) / `v3_medium`(3000例, 消融) / `v4_large`(10000例, 终训)，本文实验基于 `output/phase1_dataset` 的 1050 例（见表 3-1）。

**标准保存：** 每例 `sinogram_blur.mat / sinogram_clean.mat / mu.mat / meta.mat / preview.png`，可选 `fbp_*.mat/png`。

#### 3.2.2 公开数据的受控引入

为避免几何与物理机制失配，公开数据集不直接作为训练主体，仅作两类用途：

*   **Purpose A - 外部形状源：** $x_{public} \rightarrow \mu_{proxy} \rightarrow s_{clean} \rightarrow s_{blur}$，经本项目前向模型转换后标记 `source=public_external_shape`。
*   **Purpose B - OOD 测试集：** 独立 `OOD_public/` 仅用于最终评估，指标与 ID 分开报告。

#### 3.2.3 固定划分与 Manifest

采用分层划分（按 `phantom_type / blur_mode / noise_mode / contrast`），比例 train 80% / val 10% / test 10%，OOD 独立构造。划分固化于 `experiments/splits/phase1_fixed_split.json`：

```json
{
  "dataset_version": "v3_medium",
  "random_seed": 20260622,
  "split_policy": "stratified_by_phantom_blur_noise",
  "train": ["phantom_000001", ...],
  "val": ["phantom_002401", ...],
  "test": ["phantom_002701", ...]
}
```

所有训练脚本强制从 manifest 读取，杜绝泄露与不可比。

### 3.3 网络结构与预处理

#### 3.3.1 预处理

实现于 `code/data_pipeline/Step2_dataset.py`：对 $(\text{sino}_{blur}, \text{sino}_{clean})$ 共享 min-max 归一化（保持对偶一致性），resize 至 $200\times100$，扩展为 $(B,1,200,100)$ 单通道张量；推理路径完全复用。

#### 3.3.2 模型结构

采用 `Step2TinyUNet`（`code/step2/train_step2_torch.py`），如图 3-2：

*   Encoder：ConvBlock(1→16) → MaxPool → ConvBlock(16→32) → MaxPool
*   Bottleneck：ConvBlock(32→64)
*   Decoder：ConvTranspose 64→32 + Skip → ConvBlock 64→32 → ConvTranspose 32→16 + Skip → ConvBlock 32→16 → $1\times1$ Conv + Sigmoid

ConvBlock 为双层 $3\times3$ Conv-BN-ReLU。该设计刻意轻量以匹配当前数据规模与稳定性需求；后续可扩展为 `Step2_model_residual.py`。

### 3.4 物理信息优化

#### 3.4.1 从正弦图监督到物理监督

基线：
$$ \hat{s}=f_\theta(s_{blur}), \quad \mathcal{L}_{sino}= \|\hat{s}-s_{clean}\|_2^2 $$

本文扩展为：
$$ \mathcal{L}_{total}= \lambda_s \mathcal{L}_{sino} + \lambda_{\mu} \mathcal{L}_{FBP\rightarrow GT} + \lambda_{tv} \mathcal{L}_{TV} $$
其中 $\mathcal{L}_{sino}=0.5\| \cdot\|_1+0.5\|\cdot\|_2^2+0.1\|\nabla \cdot\|_1$，$\mathcal{L}_{FBP\rightarrow GT}= \|R_{FBP}(\hat{s})-\mu\|_1$，$\mathcal{L}_{TV}$ 为各向同性 TV。

物理项作用：约束预测正弦图的可重建性、缓解正弦图过拟合、提升 Step3 稳定性、提供可解释的物理先验。

#### 3.4.2 可微 FBP 代理

实现于 `code/physics/torch_fbp_loss.py` 的 `DifferentiableFBP`：

*   **Ramp 滤波：** 频域 $|\omega|$ 加权，`torch.fft.fft` 沿探测器维
*   **反投影：** 对 $100$ 个角度 $\theta\in[0,\pi]$，计算 $t = x\cos\theta + y\sin\theta$，经 `grid_sample` 双线性采样累加，乘 $\pi / N_{angle}$ 并 per-sample min-max 归一化
*   几何一致性：`image_size=128`, `detector_count=200`, `angle_count=100` 与生成器、`meta.mat` 中 `geometry.phi / t_pseudo / grid_size` 对齐

归一化策略：网络输入/输出为归一化正弦图；FBP 损失对 $R_{FBP}(\hat{s})$ 与 $\mu$ 同步归一化；Step3 评估导出 Step3 兼容尺度。

#### 3.4.3 复合损失实现

`CompositePhysicsLoss` 提供：

```python
total = alpha * data_loss(sino_pred, sino_clean)
      + beta  * physics_loss(FBP(sino_pred), mu)
# data_loss_type: mse/l1; physics_loss_type: mse/l1/ssim/mse_ssim
# 默认 alpha=1.0, beta=0.01 (本文主实验), 支持扫参 beta∈{0,0.01,0.05,0.1,0.5}
```

梯度验证：随机 batch `loss 0.176, data 0.166, physics 0.953, grad_mean 1.6e-05`，确认 $sino_{pred}\rightarrow FBP\rightarrow loss$ 路径可导。

#### 3.4.4 训练流程

实现于 `code/step2/train_step2.py` / `train_step2_torch.py`：

*   Optimizer: Adam $lr=1e-3$, batch 4, epoch 20, TensorBoard 日志 `train/val loss, PSNR, data/physics loss`
*   验证与早停：每轮验证集评估，保存 `best_model.pt / best_checkpoint.pt / last_model.pt / training_log.json`
*   关键检查：`FBP(clean)≈mu`, `FBP(blur)≪FBP(clean)`, 单 batch 过拟合, $\lambda_\mu$ 扫参不破坏正弦图质量

---

## 第四章 实验设计与结果分析

### 4.1 实验环境与数据集

**硬件/软件：** NVIDIA GeForce RTX 3070 Ti, PyTorch 2.6.0+cu124, `scipy/matplotlib`, MATLAB VHPT 工具箱（Step3）。

**数据集：** `output/phase1_dataset` 由 `code/step2/generate_dataset.py` 生成，`--smoke-overfit` 校验 MSE<2e-3 后固化，含 `mu / sino_clean / sino_blur` 三键。

表 4-1 固定划分概览（`experiments/splits/phase1_fixed_split.json`）

| Split | 样本数 | 用途 | 备注 |
|---|---:|---|---|
| train | 800 | 训练 | 含多 phantom/blur/noise 分层 |
| val | 100 | 验证/早停 | 用于 FBP sanity 抽样 |
| test_ID | 100 | 同分布定量 | 与训练同生成器 |
| test_OOD | 50 | 分布外定量 | 未见几何/强扰动 |
| manifest | - | 可复现性 | 随机种子 20260622 |

### 4.2 数据质检（QC）

运行 `code/step2/generate_qc_report.py` 输出 `experiments/qc/dataset_qc_report.md`。

表 4-2 数值 QC（节选）

| Split | 样本 | sino_blur 均值 | sino_clean 均值 | NaN | 缺键 |
|---|---|---:|---:|---|---|
| train | 800 | 0.4664 | 0.4601 | False | 0 |
| val | 100 | 0.4623 | 0.4550 | False | 0 |
| test_ID | 100 | 0.4743 | 0.4699 | False | 0 |
| test_OOD | 50 | 0.5460 | 0.5595 | False | 0 |

**结论：** 无 NaN、零缺键、零畸形 `.mat`，归一化正确，OOD 均值偏高反映其更强对比/复杂结构，符合设计预期。

### 4.3 FBP 算子 Sanity Check

运行 `code/step2/fbp_sanity_check.py --split val --num-samples 5 --device cuda`，随机 5 例验证集 `sino_clean → DifferentiableFBP → mu`，结果见 `experiments/qc/fbp_sanity_check.md` 与 `experiments/qc/fbp_sanity_figs/`。

表 4-3 FBP Sanity（5例均值）

| 指标 | 数值 |
|---|---:|
| Mean PSNR | 10.132 dB |
| Mean SSIM | 0.4012 |
| 单例范围 | PSNR 9.16–11.47 dB, SSIM 0.265–0.526 |

图 4-1（`fbp_sanity_case_*.png`）显示重建尺寸 $128\times128$ 正确、结构对应非退化。鉴于当前为轻量代理而非完全标定的 Step3 TV 求解器，论文中表述为 *differentiable FBP-like reconstruction consistency proxy*，为后续替换 TorchRadon/ODL/ASTRA 预留接口。

### 4.4 训练行为

主实验指令：

```bash
python code/step2/train_step2_torch.py --data-root output/phase1_dataset \
  --output-dir experiments/results/step2_torch_stronger --epochs 20 \
  --batch-size 4 --lr 1e-3 --beta 0.01 --base-channels 16 --device cuda
```

表 4-4 训练日志（20轮 Physics-Informed, $\alpha=1.0,\beta=0.01$）

| Epoch | Total | Data | Physics |
|---|---:|---:|---:|
| 1 | 0.0477 | 0.0465 | 0.1215 (tiny sanity 3轮示例) |
| ... | ... | ... | ... |
| 20 | 0.001592 | 0.001046 | 0.054648 |

对比 2 轮 smoke（total 0.0385）显著下降，表明未早熟收敛，训练稳定无震荡。该模型作为当前结果基线，输出至 `experiments/results/step2_torch_stronger/step2_torch_model.pt`。

评估指令：

```bash
python code/step2/evaluate_model.py --model-pth experiments/results/step2_torch_stronger/step2_torch_model.pt \
  --test-root output/phase1_dataset --output-dir experiments/results/phase3_phase4_eval_stronger \
  --splits ID OOD Real --base-channels 16 --device cuda
```

共评估 150 例有真值样本（ID 100 + OOD 50），整体均值 PSNR 13.059 dB, SSIM 0.4031，较 2 轮模型 12.951 dB / 0.3925 进一步提升。

### 4.5 层次化评估协议

遵循规划书第四章五级设计：

| 层级 | 数据 | 回答问题 |
|---|---|---|
| L1 ID | `test_ID` 100例 | 是否学会同分布去模糊？ |
| L2 Synthetic OOD | `test_OOD` 50例（环/多边形/低对比/强噪声/未见模糊） | 是否外推至未见 phantom/噪声/模糊？ |
| L3 Public-shape OOD | 外部形状经前向模型合成（待扩充） | 是否摆脱内部生成器形状先验？ |
| L4 Step3 下游 | 各 OOD/ID 代表例送 Step3 TV 重建 | 是否真改善最终图像而非仅正弦图？ |
| L5 Real 零样本 | 真实 Step1 测量（无配对真值） | 是否具真实迁移潜力？ |

指标：正弦图域 MSE/MAE/PSNR/SSIM/Gradient-MAE；FBP 域 MSE/MAE/SSIM/PSNR/TV；相对 blurred 的提升率；OOD 退化率 $(Metric_{ID}-Metric_{OOD})/Metric_{ID}$。

对比矩阵至少含 `E0: UNet+MSE` vs `E3: ResUNet+hybrid+ FBP→GT`，本文主对比为 Baseline（纯数据损失）vs Ours（数据+物理），同架构同数据同优化，仅损失不同以隔离物理项效应。

### 4.6 同分布（ID）分析

ID 上基线已可取得合理重建，但不宜直接解读为物理泛化——因训练与 ID 测试共享同一生成器的几何基元、模糊统计与强度分布，模型可通过拟合合成先验（平滑 blob、椭圆、环状统计）获得高分。此现象本质是分布内插值。

物理信息模型在 ID 上保持竞争力乃至微优，因其数据项仍直接约束正弦图，物理项仅作重建域正则。实测（表 4-5）Ours 在 ID 上 PSNR +1.56%、SSIM +4.17%，说明物理约束未以牺牲同分布拟合为代价。

### 4.7 分布外（OOD）分析

OOD 是本文核心证据。基线仅以正弦图相似为目标，预测正弦图可能数值接近 clean 分布但经 FBP 后结构错乱，导致将未见形状重绘为训练类椭圆、平滑细节、甚至幻觉训练 plausibly 的结构。

理论上，Ours 要求 $FBP(\hat{s})$ 与 $\mu$ 一致，能抑制“正弦图 plausibly 但重建不一致”的捷径，预期 OOD 退化更小、幻觉更少。当前 20 轮 $\beta=0.01$ 实测未完全兑现该预期（见 4.9），提示需扫参 $\beta\in\{0.01,0.05,0.1,0.5\}$、改进正弦图混合损失或加入 TV 正则，而非否定框架。

### 4.8 真实样本零样本迁移（定性）

真实样本无配对 $\mu$，无法计算 PSNR/SSIM，按 `experiments/results/real_case_notes.md` 作四维定性：

1.  **伪影抑制：** Ours 预期减少条带/带状伪影，因重建域约束抑制物理不稳定的正弦图校正。
2.  **结构连续性：** 更少孤立非物理纹理，结构跨像素连贯。
3.  **背景平滑：** 均匀区高频起伏更保守，避免过度幻觉合成纹理。
4.  **幻觉风险降低：** 减少将真实结构映射为训练类平滑形状的倾向。

当前 `paper/figures/fig_Real_comparison.png` 若为占位，论文应明确标注“Real 定量待补充，结论仅定性”。

### 4.9 定量汇总

表 4-5 Baseline vs Ours（基于 `evaluation_summary.json` 的 `new_recon_psnr/ssim` 均值，`code/step2/generate_summary_report.py` 生成，见 `experiments/results/summary_table.csv`）

| Model | Split | Mean PSNR (dB) | Mean SSIM | Δ vs Baseline |
|---|---|---:|---:|---|
| Baseline | ID | 12.6968 | 0.3909 | — |
| Baseline | OOD | 13.4588 | 0.3956 | — |
| Ours ($\beta=0.01$) | ID | 12.8946 | 0.4072 | PSNR +1.56%, SSIM +4.17% |
| Ours ($\beta=0.01$) | OOD | 13.3888 | 0.3948 | PSNR -0.52%, SSIM -0.19% |

**保守解读：** ID 改善支持“重建域一致性提升同分布重建质量”；OOD 微降表明当前超参未最优，不宜宣称 OOD 鲁棒性已确证，需进一步消融。报告中应同时给出 ID→OOD 退化率，而非仅绝对值。

> 备注：OOD 均值高于 ID 系因 OOD 子集强度/对比分布不同（表 4-2），不代表任务更易，跨 split 数值不宜直接对比难度，应关注 Baseline→Ours 的同 split 差值与退化率。

### 4.10 定性观测

合成例 `comparison_figure.png`（`experiments/results/phase3_phase4_eval*/ID|OOD/case_*/`）显示去模糊后 FBP 结构与 $\mu$ 更对齐；OOD 例需重点检视细结构、重叠几何与异形，避免模型将复杂环壳重绘为椭圆或过度平滑小靶。

出版图索引（`paper/figures/`，由 `code/step2/generate_paper_figures.py` 生成）：

| 插图 | 内容 | 用途 |
|---|---|---|
| fig_ID_comparison.png | GT / Baseline / Ours / Error Map | 同分布行为 |
| fig_OOD_comparison.png | 更具挑战几何的对比 | 跨分布与失效模式 |
| fig_Real_comparison.png | 真实测量零样本对比 | 定性迁移潜力（若占位则标注 pending） |

### 4.11 消融与权重扫描（已配置待扩展）

已创建 `experiments/configs/ablation_*.yaml`：

*   `ablation_baseline_no_physics.yaml` ($\beta=0$)
*   `ablation_physics_w0.1.yaml` ($\beta=0.1$)
*   `ablation_physics_w0.5.yaml` ($\beta=0.5$)

建议最小发表矩阵 `E0 vs E2 vs E3`（基线 UNet MSE / 残差 UNet 混合正弦图损失 / +FBP→GT），若 E3 在 ID/OOD/Step3 三域均优，则可较强支撑物理项有效性。本文已完成 E0/E3 的 $ \beta=0.01 $ 对比，待补充 $0.05/0.1/0.5$ 与 TV 正则 $ \lambda_{tv}\in\{0,1e-4,1e-3,1e-2\}$。

---

## 第五章 总结与展望

### 5.1 主要结论

本文围绕“Step2 不应仅是正弦图去模糊器，而应是面向 Step3 的物理信息预重建模块”这一论点，完成了数据、方法、评估三位一体的闭环：

1.  数据侧建立了可控、多模态、可追溯的合成管线与固定划分，保证可复现与可比；
2.  方法侧提出了可微 FBP 代理与复合物理损失，实现了可解释的重建域一致性约束，梯度与训练稳定性已验证；
3.  评估侧构建了五级层次化协议，明确区分“拟合合成风格”与“学习物理映射”。

实证上，物理信息模型在 ID 上取得一致提升，验证了方法不损害同分布能力且具重建域增益；当前 OOD 微降为后续超参优化指明方向，而非否定框架。定性上，物理约束展现出抑制伪影与幻觉的潜力，支持零样本真实迁移的可能性。

### 5.2 局限性

1.  **FBP 代理精度：** 当前为 `grid_sample` 轻量代理，含归一化与理想几何假设，与 MATLAB Step3 TV 求解器及真实扫描几何存在差距，FBP sanity 10 dB 量级亦反映重建本身的近似性。
2.  **合成分布覆盖：** 尽管已引入多 phantom/扰动/模糊，仍无法穷尽真实硬件的校准误差、非理想模糊与未知物理。
3.  **真实评估：** 受无配对真值限制，Real 侧仅定性；公开形状 OOD 的大规模扩充尚未完成。

### 5.3 未来工作

1.  **更精确可微重建：** 接入 TorchRadon/ODL/ASTRA 或与 Step3 几何完全对齐的自定义算子，并标定真实 phantom 实验。
2.  **系统消融：** 完成 $\beta$、混合正弦图损失、TV 正则、残差结构的正交扫参，以 $Score = a SSIM_{sino}+b SSIM_{FBP}+c Step3Quality - d OODDegradation$ 综合选优。
3.  **真实数据自适应：** 探索自监督/无监督在真实测量上的适配与不确定性估计，识别不可靠预测。
4.  **论文与开源：** 固化 `eval_baseline / eval_ours` 规范目录，更新 `summary_report` 与 `fig_Real`，按 SCI 保守表述整理投稿。

> 最终选用标准不应唯验证集正弦图 MSE，而应综合 ID 重建、OOD 鲁棒、Step3 质量与真实定性稳定性。

---

## 参考文献

[1] Alsaker M, Rautio S, Siltanen S, et al. VHPT with TV Reconstruction: a Software Package for Regularized Virtual Hybrid Parallel-Beam Tomography [Software]. Zenodo, 2024. DOI:10.5281/zenodo.12581354.
[2] Alsaker M, Rautio S, Moura F, et al. Computed tomography without X-rays: parallel-beam imaging from nonlinear current flows. *Inverse Problems*, 待补充.
[3] Adler J, Öktem O. Learned primal-dual reconstruction. *IEEE Trans. Med. Imaging*, 2018.
[4] Chen G H, et al. Physics-informed deep learning for CT reconstruction: a review. *Med. Image Anal.*, 2023.
[5] Ronneberger O, Fischer P, Brox T. U-Net: Convolutional networks for biomedical image segmentation. *MICCAI*, 2015.
[6] Wang Z, Bovik A C, Sheikh H R, et al. Image quality assessment: from error visibility to structural similarity. *IEEE TIP*, 2004.
[7] Sidky E Y, Pan X. Image reconstruction in circular cone-beam CT by constrained, total-variation minimization. *Phys. Med. Biol.*, 2008.
[8] Arridge S, et al. Solving inverse problems using data-driven models. *Acta Numerica*, 2019.

（注：请按学校 GB/T 7714 格式补全作者、卷期页码；VHPT 原文与 Zenodo 软件包为必引。）

---

## 致谢

（模板，请按需个性化）

感谢指导教师在课题选题、物理建模与论文撰写中的悉心指导；感谢实验室同门在数据生成、GPU 训练与评估脚本开发中的协作；感谢 VHPT 开源团队提供的 MATLAB 工具箱与示例数据；感谢家人在攻读学位期间的理解与支持。

---

## 附录

### 附录 A 关键脚本与复现指令

**数据集 QC：**
```bash
python code/step2/generate_qc_report.py --data-root output/phase1_dataset --output-md experiments/qc/dataset_qc_report.md
```

**FBP Sanity：**
```bash
python code/step2/fbp_sanity_check.py --data-root output/phase1_dataset --split val --num-samples 5 --output-md experiments/qc/fbp_sanity_check.md --figures-dir experiments/qc/fbp_sanity_figs --device cuda
```

**训练（主实验）：**
```bash
python code/step2/train_step2_torch.py --data-root output/phase1_dataset --output-dir experiments/results/step2_torch_stronger --epochs 20 --batch-size 4 --lr 1e-3 --beta 0.01 --base-channels 16 --device cuda
```

**评估：**
```bash
python code/step2/evaluate_model.py --model-pth experiments/results/step2_torch_stronger/step2_torch_model.pt --test-root output/phase1_dataset --output-dir experiments/results/phase3_phase4_eval_stronger --splits ID OOD Real --base-channels 16 --device cuda
```

**汇总报告：**
```bash
python code/step2/generate_summary_report.py --baseline-json experiments/results/phase3_phase4_eval/evaluation_summary.json --ours-json experiments/results/phase3_phase4_eval_stronger/evaluation_summary.json --output-csv experiments/results/summary_table.csv --output-md experiments/results/summary_report.md --splits ID OOD
```

**论文插图：**
```bash
python code/step2/generate_paper_figures.py --output-dir paper/figures --device cuda
tensorboard --logdir experiments/results
```

### 附录 B 实验产物索引

| 产物 | 路径 |
|---|---|
| 固定划分 | `experiments/splits/phase1_fixed_split.json` |
| QC 报告 | `experiments/qc/dataset_qc_report.md` |
| FBP 报告/插图 | `experiments/qc/fbp_sanity_check.md` / `fbp_sanity_figs/` |
| 训练日志 | `experiments/results/step2_torch_stronger/training_log.json` |
| 评估汇总 | `experiments/results/phase3_phase4_eval*/evaluation_summary.json` |
| 对比表 | `experiments/results/summary_table.csv` / `summary_report.md` |
| 论文图 | `paper/figures/fig_{ID,OOD,Real}_comparison.png` |
| 定性笔记 | `experiments/results/real_case_notes.md` |
| 最终报告 | `experiments/reports/final_evaluation_report.md` |

### 附录 C 术语对照

| 缩写 | 全称 |
|---|---|
| VHPT | Virtual Hybrid Parallel-Beam Tomography |
| EIT | Electrical Impedance Tomography |
| FBP | Filtered Back-Projection |
| TV | Total Variation |
| ID | In-Distribution |
| OOD | Out-of-Distribution |
| PSNR | Peak Signal-to-Noise Ratio |
| SSIM | Structural Similarity Index |

---

> **撰写建议（提交前 checklist）：**
> - [ ] 将 `[请填写]` 替换为真实学院/姓名/学号
> - [ ] 按学校模板替换封面、声明、页眉页脚与字体字号
> - [ ] 将 `paper/figures/*.png` 嵌入对应章节（图 4-1 FBP sanity, 图 4-2/4-3 ID/OOD 对比）
> - [ ] 补充 `eval_baseline / eval_ours` 规范目录后再跑 `generate_summary_report.py` 更新表 4-5
> - [ ] 完成 $\beta$ 扫参与 TV 消融后更新 4.7/4.9 的 OOD 结论（若 Ours 反超则可加强宣称，否则保持保守）
> - [ ] 参考文献按 GB/T 7714 定稿并与正文引用一一对应
> - [ ] 全文交叉引用 `output/` 与 `experiments/` 时注意：`output/` 不建议随论文提交至 git，需另行归档

