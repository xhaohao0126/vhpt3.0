# VHPT Evaluation Report

Generated: 06-Jun-2026 13:29:36

| Target | Model | Reconstruction | Status |
|--------|-------|----------------|--------|
| Data_S1 | model_140224 | FBP | OK |
| Data_S1 | model_140224 | TV | OK |
| Data_S1 | my_model | FBP | OK |
| Data_S1 | my_model | TV | OK |
| Data_S2 | model_140224 | FBP | OK |
| Data_S2 | model_140224 | TV | OK |
| Data_S2 | my_model | FBP | OK |
| Data_S2 | my_model | TV | OK |
| Data_S3 | model_140224 | FBP | OK |
| Data_S3 | model_140224 | TV | OK |
| Data_S3 | my_model | FBP | OK |
| Data_S3 | my_model | TV | OK |

## How to reproduce

1. `matlab -batch "Step0_run_step1_batch"`
2. `python code/step2/Step2_runthis.py --model experiments/results/models/model_140224 --denormalize`
3. `python code/step2/Step2_runthis.py --model experiments/results/models/my_model_v2 --denormalize --output-dir experiments/results/runs/deblurred_sinograms/my_model_v2`
4. `matlab -batch "Step3_run_batch('experiments/results/runs/deblurred_sinograms/','both')"`
5. `matlab -batch "Step3_run_batch('experiments/results/runs/deblurred_sinograms/my_model_v2/','both')"`
