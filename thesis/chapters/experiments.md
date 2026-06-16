# Experiments

## Experimental setup

The Step 2 experiments were run on the shared training data prepared under the project data pipeline. The main training run uses the current Step 2 model version stored in `experiments/results/models/my_model_v2/`.

The result and evaluation artifacts are organized under `experiments/results/` to preserve a clean boundary between code, experiments, and thesis writing.

## Training dynamics

The structured training history in `training_log.json` provides the source of truth for the learning curves. The corresponding figure is generated from the logged loss history and stored as a final presentation asset for the thesis.

## Evaluation summary

Two evaluation summaries are available from the current experiment outputs:

- `metrics_all_phantoms.txt` summarizes the distribution of reconstruction error over all evaluated phantoms.
- `metrics_training_domain.txt` compares the current model with the reference baseline on selected training-domain phantoms.

These results support both the qualitative narrative and the quantitative comparison in the thesis.

## Key results to report

- The model converges smoothly during training.
- The all-phantom summary provides a compact overall performance description.
- The training-domain comparison shows how the current model performs relative to the baseline.

## Notes for thesis integration

When writing the thesis, keep the discussion aligned with the current Step 2 main model and reference the exact experiment outputs used for each figure or table.
