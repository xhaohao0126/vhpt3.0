# Architecture Overview

This repository is organized into three isolated domains:

## `code/`
Pure implementation code only.

- Core algorithms
- Data processing utilities
- Model definitions
- Unit tests

Rules:
- No experimental logs
- No generated results
- No thesis drafts

## `experiments/`
Execution and artifacts area.

- Experiment configs
- Run scripts
- Logs
- Checkpoints
- Result files and figures generated from runs

Rules:
- Scripts may import from `code/`
- Do not reimplement core logic here
- Keep each experiment in a clearly named folder or versioned output path

## `thesis/`
Writing and publication area.

- LaTeX or Markdown source
- References
- Final presentation-quality figures

Rules:
- No data processing scripts
- Figures should be referenced from `experiments/results/` or copied in as final assets

## Current Step 2 layout notes

- `code/data_pipeline/Step2_paths.py` defines shared default paths for training and deblurring.
- `code/step2/Step2_runthis.py` performs inference on blurred sinograms using the trained model.
- `Step2_train.py` is a training entrypoint and should be treated as a code-side executable.
- `experiments/results/` stores model outputs, logs, and evaluation artifacts.
- `plot_training_curve.py` is a utility for reading logs and generating a training curve figure.
