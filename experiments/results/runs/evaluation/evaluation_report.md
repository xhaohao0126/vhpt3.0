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
2. `python Step2_runthis.py --model Step2_models/model_140224 --denormalize`
3. `python Step2_runthis.py --model Step2_models/my_model --denormalize --output-dir output/deblurred_sinograms/my_model`
4. `matlab -batch "Step3_run_batch('output/deblurred_sinograms/','both')"`
5. `matlab -batch "Step3_run_batch('output/deblurred_sinograms/my_model/','both')"`
