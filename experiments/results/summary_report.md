# Baseline vs Ours Summary Report

## ID/OOD quantitative summary

| Model | Split | Mean PSNR (dB) | Mean SSIM | Delta vs Baseline |
|---|---|---:|---:|---:|
| Baseline | ID | 12.6968 | 0.3909 | 0.00% |
| Baseline | OOD | 13.4588 | 0.3956 | 0.00% |
| Ours | ID | 12.8946 | 0.4072 | PSNR +1.56%; SSIM +4.17% |
| Ours | OOD | 13.3888 | 0.3948 | PSNR -0.52%; SSIM -0.19% |

## Automated conclusion

On ID, Ours improves reconstruction quality relative to Baseline with PSNR delta +1.56% and SSIM delta +4.17%. On OOD, Ours changes reconstruction quality relative to Baseline with PSNR delta -0.52% and SSIM delta -0.19%. The negative OOD PSNR delta suggests that the current physics weight should be revisited before claiming improved OOD robustness.

## Notes

- Metrics are computed from `new_recon_psnr` and `new_recon_ssim` in `evaluation_summary.json`.
- Only records with available ground truth are included in the mean metrics.
- Real-case samples without ground truth are excluded from this quantitative summary and should be discussed qualitatively.
