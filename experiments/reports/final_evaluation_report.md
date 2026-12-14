# Final Evaluation Report

## 1. Overview

This report summarizes the final experimental status of the Step2 physics-informed deblurring study. The overall objective is to evaluate whether adding reconstruction-domain physical consistency improves the robustness of a sinogram deblurring model beyond simple in-distribution fitting. The evaluation loop includes dataset quality control, quantitative ID/OOD comparison, publication figure preparation, and qualitative real-case interpretation.

The compared models are:

- **Baseline:** trained using only sinogram-domain data loss.
- **Ours:** trained using a composite objective with sinogram-domain data loss and FBP-to-GT physics loss.

The key scientific question is whether the learned model merely overfits the synthetic generator or whether it learns a more transferable physical correction rule.

---

## 2. Dataset QC Summary

The fixed Phase 1 dataset was checked using the generated QC script. The dataset is stored under `output/phase1_dataset`, and the formal QC report is available at:

```text
experiments/qc/dataset_qc_report.md
```

The split-level summary is:

| Split | Samples | sino_blur min | sino_blur max | sino_blur mean | sino_blur NaN | sino_clean min | sino_clean max | sino_clean mean | sino_clean NaN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 800 | 0.000000 | 1.000000 | 0.466409 | False | 0.000000 | 1.000000 | 0.460057 | False |
| val | 100 | 0.000000 | 1.000000 | 0.462262 | False | 0.000000 | 1.000000 | 0.454972 | False |
| test_ID | 100 | 0.000000 | 1.000000 | 0.474345 | False | 0.000000 | 1.000000 | 0.469869 | False |
| test_OOD | 50 | 0.000000 | 1.000000 | 0.545991 | False | 0.000000 | 1.000000 | 0.559523 | False |

No missing required keys or malformed `.mat` files were detected in the main train/validation/test splits. The absence of NaN values in both blurred and clean sinograms confirms that the generated dataset is numerically valid for supervised training and evaluation.

The formal split manifest has also been archived at:

```text
experiments/splits/phase1_fixed_split.json
```

This ensures that the training, validation, ID test, and OOD test sets are fixed and reproducible.

---

## 3. FBP Sanity Check Summary

A lightweight FBP-like differentiable reconstruction operator is used as the reconstruction-domain proxy for physics-informed training. A sanity check was performed on five randomly selected validation samples by reconstructing `sino_clean` and comparing the result with the corresponding `mu`.

The report is stored at:

```text
experiments/qc/fbp_sanity_check.md
```

Summary statistics:

| Metric | Value |
|---|---:|
| Number of checked validation samples | 5 |
| Mean PSNR | 10.132 dB |
| Mean SSIM | 0.4012 |

The generated sanity-check figures are stored under:

```text
experiments/qc/fbp_sanity_figs/
```

These results verify that the FBP operator produces non-degenerate reconstructions with the expected spatial dimensions and structural correspondence to `mu`. The operator should nevertheless be described as a differentiable FBP-like proxy rather than a fully calibrated Step3 TV solver.

---

## 4. Quantitative ID/OOD Comparison

The quantitative comparison was generated from `evaluation_summary.json` files using the summary script. The final machine-readable and Markdown reports are stored at:

```text
experiments/results/summary_table.csv
experiments/results/summary_report.md
```

The current ID/OOD summary is:

| Model | Split | Mean PSNR (dB) | Mean SSIM | Delta vs Baseline |
|---|---|---:|---:|---:|
| Baseline | ID | 12.6968 | 0.3909 | 0.00% |
| Baseline | OOD | 13.4588 | 0.3956 | 0.00% |
| Ours | ID | 12.8946 | 0.4072 | PSNR +1.56%; SSIM +4.17% |
| Ours | OOD | 13.3888 | 0.3948 | PSNR -0.52%; SSIM -0.19% |

On the in-distribution split, Ours improves both PSNR and SSIM relative to the Baseline, suggesting that the physics-informed objective does not compromise same-distribution fitting and may improve reconstruction-domain consistency. On the OOD split, the current Ours model is slightly below the Baseline in both PSNR and SSIM. This indicates that the present physics weight and training setup should be interpreted conservatively: the current results support improved ID reconstruction quality, but they do not yet provide strong quantitative evidence of improved OOD robustness.

This outcome is scientifically useful because it identifies the next optimization direction. In particular, future training should revisit the physics weight, perform a systematic beta sweep, and potentially add hybrid sinogram loss or TV regularization before making a strong claim about OOD generalization.

---

## 5. Paper Figure Index

Publication-oriented figures were generated using:

```text
code/step2/generate_paper_figures.py
```

The intended figure directory is:

```text
paper/figures/
```

The figure meanings are:

| Figure | Description | Intended manuscript use |
|---|---|---|
| `fig_ID_comparison.png` | Representative in-distribution comparison. Columns show Ground Truth, Baseline reconstruction, Ours reconstruction, and Ours-vs-GT error map. | Demonstrates same-distribution reconstruction behavior. |
| `fig_OOD_comparison.png` | Representative out-of-distribution comparison using a more challenging geometry. | Used to discuss cross-distribution behavior and possible failure modes. |
| `fig_Real_comparison.png` | Representative real-case comparison when real evaluation records are available. | Used only for qualitative zero-shot transfer discussion. |

At the current checkpoint, ID and OOD figures can be generated from the available synthetic evaluation summaries. The Real-case figure may be a placeholder if no actual `Real/case_001` record exists in the evaluation summary. In that case, the manuscript should not overstate real-data conclusions and should clearly label real-case analysis as qualitative or pending.

---

## 6. Real-case Qualitative Analysis

The detailed qualitative notes are stored at:

```text
experiments/results/real_case_notes.md
```

Because real measurements generally do not provide paired ground-truth attenuation maps, PSNR and SSIM cannot be computed for Real cases. The analysis should therefore focus on qualitative criteria, including artifact suppression, structural continuity, background smoothness, and the absence of synthetic-style hallucination.

The main qualitative observations to report are:

1. **Artifact suppression.** The Physics-Informed model is expected to reduce visually dominant streak-like or band-like artifacts compared with a data-only Baseline, because the reconstruction-domain constraint discourages physically unstable sinogram corrections.

2. **Structural continuity.** Ours should be evaluated by whether reconstructed structures remain spatially coherent and physically plausible, rather than fragmenting into isolated generator-like textures.

3. **Background smoothness.** Homogeneous background regions should exhibit reduced high-frequency fluctuations without excessive smoothing of meaningful boundaries.

4. **Reduced hallucination risk.** The FBP-to-GT loss can reduce the tendency to impose synthetic-generator priors on real measurements, although this claim should be verified with real-case figures and, ideally, expert review.

These observations should be interpreted as supporting qualitative evidence rather than standalone quantitative proof.

---

## 7. Public-shape OOD Evaluation Protocol

The Public-shape OOD protocol is designed to test whether the model generalizes beyond the internal synthetic generator. External public images or masks are used only as independent shape sources. They are converted into proxy attenuation maps, passed through the same forward model, and used to generate paired clean and blurred sinograms.

The protocol consists of:

1. Collecting external public shapes that differ from the internal phantom generator.
2. Converting them into normalized attenuation-like proxy maps.
3. Simulating clean and blurred sinograms using the project forward model.
4. Evaluating Baseline and Ours without additional fine-tuning.
5. Reporting metrics separately from real-case results.

This protocol introduces a controlled shape-distribution shift while preserving known ground truth. It can provide stronger evidence against synthetic-generator overfitting than ID testing alone. However, it should not be interpreted as equivalent to real measured data, because public-shape OOD sinograms remain simulated and do not include all device-specific effects.

---

## 8. Final Interpretation

The project has established a complete training and evaluation pipeline for Step2 physics-informed sinogram deblurring. The dataset is numerically valid, the split manifest is fixed, the FBP-like reconstruction operator has passed a basic sanity check, and quantitative ID/OOD evaluation is automated.

The current results show that the Physics-Informed model improves ID reconstruction quality relative to the Baseline. However, the OOD metrics are slightly lower than the Baseline in the current run, indicating that further ablation is needed before claiming robust OOD superiority. This finding does not invalidate the physics-informed framework; rather, it suggests that the loss weighting, sinogram loss design, and reconstruction-domain regularization should be further optimized.

For manuscript writing, the safest conclusion is:

> The proposed physics-informed training objective improves in-distribution reconstruction quality and provides a principled mechanism for enforcing reconstruction-domain consistency. Current OOD results are competitive but do not yet conclusively demonstrate superior cross-distribution robustness, motivating further beta-weight tuning, hybrid sinogram loss, and public-shape OOD validation.

This conservative interpretation is consistent with SCI-style reporting and avoids overclaiming beyond the available evidence.
