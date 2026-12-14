# Dataset QC Report

Dataset root: `output\phase1_dataset`

## Split summary

| Split | Samples | sino_blur min | sino_blur max | sino_blur mean | sino_blur NaN | sino_clean min | sino_clean max | sino_clean mean | sino_clean NaN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 800 | 0.000000 | 1.000000 | 0.466409 | False | 0.000000 | 1.000000 | 0.460057 | False |
| val | 100 | 0.000000 | 1.000000 | 0.462262 | False | 0.000000 | 1.000000 | 0.454972 | False |
| test_ID | 100 | 0.000000 | 1.000000 | 0.474345 | False | 0.000000 | 1.000000 | 0.469869 | False |
| test_OOD | 50 | 0.000000 | 1.000000 | 0.545991 | False | 0.000000 | 1.000000 | 0.559523 | False |
| smoke_5 | 0 | N/A | N/A | N/A | False | N/A | N/A | N/A | False |

## Integrity checks

No missing required keys or malformed `.mat` files were found.

## Machine-readable summary

```json
{
  "train": {
    "sample_count": 800,
    "sino_blur": {
      "min": 0.0,
      "max": 1.0,
      "mean": 0.46640853883785643,
      "has_nan": false
    },
    "sino_clean": {
      "min": 0.0,
      "max": 1.0,
      "mean": 0.4600565436846856,
      "has_nan": false
    },
    "missing_required_keys": [],
    "malformed_cases": []
  },
  "val": {
    "sample_count": 100,
    "sino_blur": {
      "min": 0.0,
      "max": 1.0,
      "mean": 0.4622623596508688,
      "has_nan": false
    },
    "sino_clean": {
      "min": 0.0,
      "max": 1.0,
      "mean": 0.45497193572333816,
      "has_nan": false
    },
    "missing_required_keys": [],
    "malformed_cases": []
  },
  "test_ID": {
    "sample_count": 100,
    "sino_blur": {
      "min": 0.0,
      "max": 1.0,
      "mean": 0.4743447754783642,
      "has_nan": false
    },
    "sino_clean": {
      "min": 0.0,
      "max": 1.0,
      "mean": 0.46986887800406324,
      "has_nan": false
    },
    "missing_required_keys": [],
    "malformed_cases": []
  },
  "test_OOD": {
    "sample_count": 50,
    "sino_blur": {
      "min": 0.0,
      "max": 1.0,
      "mean": 0.5459914363046008,
      "has_nan": false
    },
    "sino_clean": {
      "min": 0.0,
      "max": 1.0,
      "mean": 0.5595231028353435,
      "has_nan": false
    },
    "missing_required_keys": [],
    "malformed_cases": []
  },
  "smoke_5": {
    "sample_count": 0,
    "sino_blur": {
      "min": NaN,
      "max": NaN,
      "mean": NaN,
      "has_nan": false
    },
    "sino_clean": {
      "min": NaN,
      "max": NaN,
      "mean": NaN,
      "has_nan": false
    },
    "missing_required_keys": [],
    "malformed_cases": []
  }
}
```
