# Method

## Step 2 overview

This step addresses sinogram deblurring with a compact U-Net-style model. The pipeline takes blurred sinograms as input, normalizes and resizes them to the network input shape, and predicts restored sinograms with the same spatial resolution.

## Data preprocessing

The shared preprocessing logic is implemented in `code/data_pipeline/Step2_dataset.py` and used by both training and inference.

- Training pairs are loaded from the Step 2 training data root.
- Blur and clean sinograms are normalized using a shared min-max range for each phantom pair.
- Inputs are resized to `200 x 100` and expanded to a single-channel tensor format.
- Inference uses the same normalization and resizing path to keep the input distribution consistent with training.

## Model architecture

The network is defined in `code/models/Step2_model.py`.

- Encoder with two downsampling stages.
- Bottleneck with 256 feature channels.
- Decoder with two upsampling stages and skip connections.
- Final `1 x 1` convolution with sigmoid activation.

This architecture is intentionally small and stable, matching the current Step 2 experimental setup.

## Training procedure

Training is implemented in `code/step2/Step2_train.py`.

- Optimizer: Adam
- Loss: mean squared error
- Validation split: configured through the shared Step 2 path settings
- Callbacks:
  - backup and restore
  - model checkpointing
  - early stopping
  - learning-rate reduction on plateau

The training script saves the trained model and a structured `training_log.json` file under `experiments/results/models/`.

## Inference procedure

Inference is implemented in `code/step2/Step2_runthis.py`.

- Load the trained Keras model from the configured model directory.
- Read each input `.mat` sinogram file.
- Apply the same preprocessing used during training.
- Predict the deblurred sinogram.
- Save the result as a `.mat` file under `experiments/results/runs/`.

The inference script supports optional denormalization so the saved output can be used directly in downstream reconstruction steps.
