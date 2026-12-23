# FBP Sanity Check

This report reconstructs randomly selected validation `sino_clean` samples with the project DifferentiableFBP operator and compares the reconstructed images against `mu`.
Projection geometry is `legacy`.

Figures directory: `experiments\qc\thesis_v1\legacy_check`

## Summary

- Number of checked validation samples: 5
- Mean PSNR: 10.132 dB
- Mean SSIM: 0.4012

## Per-case metrics

| Case | PSNR (dB) | SSIM | Figure |
|---|---:|---:|---|
| `output\phase1_dataset\val\case_015\case_015.mat` | 11.472 | 0.5031 | `experiments\qc\thesis_v1\legacy_check\fbp_sanity_case_001.png` |
| `output\phase1_dataset\val\case_083\case_083.mat` | 9.160 | 0.2966 | `experiments\qc\thesis_v1\legacy_check\fbp_sanity_case_002.png` |
| `output\phase1_dataset\val\case_024\case_024.mat` | 9.809 | 0.4143 | `experiments\qc\thesis_v1\legacy_check\fbp_sanity_case_003.png` |
| `output\phase1_dataset\val\case_067\case_067.mat` | 9.327 | 0.2655 | `experiments\qc\thesis_v1\legacy_check\fbp_sanity_case_004.png` |
| `output\phase1_dataset\val\case_097\case_097.mat` | 10.893 | 0.5268 | `experiments\qc\thesis_v1\legacy_check\fbp_sanity_case_005.png` |

## Interpretation note

The DifferentiableFBP module is used as a lightweight reconstruction-domain proxy for physics-informed training. These sanity-check results verify that the operator produces reconstructions with the expected shape and non-degenerate structural correspondence to `mu`. It should still be described as an FBP-like proxy rather than a fully calibrated Step3 TV solver.
