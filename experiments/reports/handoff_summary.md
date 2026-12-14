# Handoff Summary

## Repository and Environment

- Workspace: `C:\Users\SEVENsecond\Desktop\vhpt3.0`
- OS: Windows
- Git repository: yes
- User preference: Chinese, action-oriented support
- Important rule: do not commit unless explicitly requested by the user.

## Recent Committed Baseline

The following commits were already created before the latest uncommitted engineering/QC work:

- `18fdd9d Add fixed-split synthetic dataset generator`
- `194a04d Add PyTorch physics-informed Step2 loss`
- `20de2be Add Step2 batch evaluation protocol`

## Completed Work in This Session

### 1. Phase 2 Training Script Completion

Added or finalized:

- `code/step2/train_step2.py`

Key features:

- Supports Baseline and Ours via `--use-physics-loss True/False`.
- Implements composite loss:

```text
Loss = alpha * Data_Loss(sino_pred, sino_clean)
     + beta  * Physics_Loss(FBP(sino_pred), mu)
```

- Uses PyTorch `DataLoader` for `.mat` dataset loading.
- Uses validation loop and Early Stopping.
- Saves:
  - `best_model.pt`
  - `best_checkpoint.pt`
  - `last_model.pt`
  - `training_log.json`
- Logs TensorBoard metrics:
  - train loss
  - validation loss
  - train/validation PSNR
  - data loss
  - physics loss

Smoke tests completed successfully for both Baseline and Ours on `output/phase1_dataset_tiny`.

### 2. Stronger Training and Evaluation Baseline

A stronger GPU training run was completed:

```bash
python "code\step2\train_step2_torch.py" --data-root "output\phase1_dataset" --output-dir "experiments\results\step2_torch_stronger" --epochs 20 --batch-size 4 --lr 1e-3 --beta 0.01 --base-channels 16 --device cuda
```

Final training result:

- total loss: `0.001592`
- data loss: `0.001046`
- physics loss: `0.054648`

Evaluation completed with:

```bash
python "code\step2\evaluate_model.py" --model-pth "experiments\results\step2_torch_stronger\step2_torch_model.pt" --test-root "output\phase1_dataset" --output-dir "experiments\results\phase3_phase4_eval_stronger" --splits ID OOD Real --base-channels 16 --device cuda
```

Result:

- total cases: `150`
- GT cases: `150`
- mean new PSNR: `13.059`
- mean new SSIM: `0.4031`

This run was marked as the current result baseline.

### 3. Thesis Integration

Updated:

- `thesis/chapters/experiments.md`

The chapter now includes:

- experimental setup
- evaluation protocol
- training behavior
- ID analysis
- OOD analysis
- real-case zero-shot transfer discussion
- quantitative summary
- qualitative observations
- limitations
- thesis-ready conclusion

The writing explicitly addresses the central research question:

> Does the model merely overfit the synthetic generator, or does it learn a transferable physical mapping?

### 4. QC and Engineering Deliverables

Created official split manifest:

- `experiments/splits/phase1_fixed_split.json`

Created and ran dataset QC script:

- `code/step2/generate_qc_report.py`
- output: `experiments/qc/dataset_qc_report.md`

QC summary:

- train: 800 samples
- val: 100 samples
- test_ID: 100 samples
- test_OOD: 50 samples
- no NaN in main splits
- no missing required keys or malformed `.mat` files

Created and ran FBP sanity check script:

- `code/step2/fbp_sanity_check.py`
- output report: `experiments/qc/fbp_sanity_check.md`
- output figures: `experiments/qc/fbp_sanity_figs/`

FBP sanity result:

- 5 validation samples
- mean PSNR: `10.132 dB`
- mean SSIM: `0.4012`

Important interpretation: describe the operator as a differentiable FBP-like proxy, not as a fully calibrated Step3 TV solver.

### 5. Ablation Configuration Files

Created:

- `experiments/configs/ablation_baseline_no_physics.yaml`
- `experiments/configs/ablation_physics_w0.1.yaml`
- `experiments/configs/ablation_physics_w0.5.yaml`

These include training hyperparameters, loss weights, dataset paths, and output paths.

### 6. Summary Report Script and Outputs

Created:

- `code/step2/generate_summary_report.py`

Generated:

- `experiments/results/summary_table.csv`
- `experiments/results/summary_report.md`

Current quantitative summary:

| Model | Split | Mean PSNR (dB) | Mean SSIM | Delta vs Baseline |
|---|---|---:|---:|---:|
| Baseline | ID | 12.6968 | 0.3909 | 0.00% |
| Baseline | OOD | 13.4588 | 0.3956 | 0.00% |
| Ours | ID | 12.8946 | 0.4072 | PSNR +1.56%; SSIM +4.17% |
| Ours | OOD | 13.3888 | 0.3948 | PSNR -0.52%; SSIM -0.19% |

Important conclusion: Ours improves ID metrics, but current OOD metrics are slightly below Baseline. Do not overclaim OOD superiority without further tuning.

### 7. Paper Figure Extraction

Created:

- `code/step2/generate_paper_figures.py`

Ran:

```bash
python "code\step2\generate_paper_figures.py" --output-dir "paper\figures" --device cuda
```

Expected outputs:

- `paper/figures/fig_ID_comparison.png`
- `paper/figures/fig_OOD_comparison.png`
- `paper/figures/fig_Real_comparison.png`

The script has fallback logic:

- Prefer `experiments/results/eval_baseline` and `experiments/results/eval_ours`.
- If absent, use:
  - `experiments/results/phase3_phase4_eval`
  - `experiments/results/phase3_phase4_eval_stronger`

Important caveat: Real figure may be a placeholder because current summaries do not include actual `Real/case_001` records.

### 8. Final Written Deliverables

Created:

- `experiments/results/real_case_notes.md`
- `experiments/reports/final_evaluation_report.md`
- `experiments/reports/handoff_summary.md`

`real_case_notes.md` includes:

- qualitative Real-case notes
- artifact suppression
- structural continuity
- background smoothness
- hallucination risk
- Public-shape OOD protocol

`final_evaluation_report.md` includes:

- dataset QC summary
- FBP sanity summary
- quantitative ID/OOD table
- paper figure index
- Real-case qualitative notes
- Public-shape OOD protocol
- conservative final interpretation

## Current Working Tree Status

At the time of this handoff, `git status --short` shows many uncommitted files. Important uncommitted additions include:

- `code/step2/train_step2.py`
- `code/step2/compare_results.py`
- `code/step2/generate_qc_report.py`
- `code/step2/fbp_sanity_check.py`
- `code/step2/generate_summary_report.py`
- `code/step2/generate_paper_figures.py`
- `experiments/configs/`
- `experiments/qc/`
- `experiments/splits/`
- `experiments/results/summary_report.md`
- `experiments/results/summary_table.csv`
- `experiments/results/real_case_notes.md`
- `experiments/reports/final_evaluation_report.md`
- `experiments/reports/handoff_summary.md`
- `paper/`
- `thesis/chapters/experiments.md`

Also present but should be handled carefully:

- `output/` contains generated dataset and should probably not be committed unless explicitly requested.
- `experiments/results/step2_*` and `phase3_phase4_eval*` contain generated model/evaluation artifacts.
- `code/**/__pycache__/` are generated caches and should not be committed.
- `README.md`, `Makefile`, and `实验与评估路线规划书.md` are modified/untracked from user/project activity; do not commit without confirmation.

## Validation Performed

Compilation/lint checks were run on newly created scripts during the session:

- `code/step2/train_step2.py`
- `code/step2/generate_qc_report.py`
- `code/step2/fbp_sanity_check.py`
- `code/step2/generate_summary_report.py`
- `code/step2/generate_paper_figures.py`

No linter errors were reported for the checked files.

## Recommended Next Actions

1. Decide whether to commit the engineering/QC deliverables.
   - Do not include `output/`, `__pycache__/`, or large generated model artifacts unless explicitly desired.
2. Re-run true Baseline/Ours evaluations into canonical directories:
   - `experiments/results/eval_baseline/`
   - `experiments/results/eval_ours/`
3. Re-run `generate_summary_report.py` using canonical directories.
4. Add actual Real-case evaluation records if available, then regenerate `fig_Real_comparison.png`.
5. Consider additional ablation/tuning before claiming OOD superiority:
   - beta sweep: `0.01`, `0.05`, `0.1`, `0.5`
   - hybrid sinogram loss
   - TV regularization
   - public-shape OOD set
6. If preparing a paper, keep the current final report conservative:
   - claim ID improvement
   - claim pipeline completeness and physics-informed mechanism
   - do not claim definitive OOD superiority based on the current table

## Key Commands for Reuse

Dataset QC:

```bash
python "code\step2\generate_qc_report.py" --data-root "output\phase1_dataset" --output-md "experiments\qc\dataset_qc_report.md"
```

FBP sanity check:

```bash
python "code\step2\fbp_sanity_check.py" --data-root "output\phase1_dataset" --split val --num-samples 5 --output-md "experiments\qc\fbp_sanity_check.md" --figures-dir "experiments\qc\fbp_sanity_figs" --device cuda
```

Summary report:

```bash
python "code\step2\generate_summary_report.py" --baseline-json "experiments\results\phase3_phase4_eval\evaluation_summary.json" --ours-json "experiments\results\phase3_phase4_eval_stronger\evaluation_summary.json" --output-csv "experiments\results\summary_table.csv" --output-md "experiments\results\summary_report.md" --splits ID OOD
```

Paper figures:

```bash
python "code\step2\generate_paper_figures.py" --output-dir "paper\figures" --device cuda
```

TensorBoard:

```bash
tensorboard --logdir "experiments\results"
```
