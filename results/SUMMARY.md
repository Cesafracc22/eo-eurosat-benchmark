# Phase 3b summary — EuroSAT full baselines

Device: CUDA. Test set size: 5400. Seed 42, 15 epochs.
Numbers from `results/*/metrics.json`.

| Experiment | Weights | Bands | batch_size (run) | Test acc | Test macro_f1 |
|---|---|---|---|---|---|
| `imagenet_rgb` | ImageNet | RGB | 64 | 0.9728 | 0.9720 |
| `sentinel2_moco` | Sentinel-2 MoCo | 13 MSI | 128 | 0.9809 | 0.9803 |

MoCo is ~0.8 pp higher on accuracy and macro-F1.

**Batch note:** ImageNet ran with `batch_size: 64` (frozen in `results/imagenet_rgb/config.yaml`). Live `configs/imagenet_rgb.yaml` now uses 256 for later runs. MoCo used `batch_size: 128` as frozen in `results/sentinel2_moco/config.yaml`.

**Artifacts**

- `results/imagenet_rgb/metrics.json`
- `results/sentinel2_moco/metrics.json`
- `results/report/REPORT.md`
