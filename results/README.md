# Results

Each experiment writes a folder:

```
results/<experiment_name>/
  config.yaml      # frozen copy of the run config
  metrics.json     # accuracy, macro-F1, per-class F1
  history.json     # train/val curves
  best.pt          # checkpoint (gitignored)
```

Commit metrics once runs are final. Do not commit checkpoints.

## Phase 3b — GPU baselines (RTX 2060, seed 42, 15 epochs)

| Experiment | Weights | Bands | Test acc | Test macro-F1 | Test n |
|---|---|---|---|---|---|
| `imagenet_rgb` | ImageNet | RGB | 0.9728 | 0.9720 | 5400 |
| `sentinel2_moco` | Sentinel-2 MoCo | 13 MSI | 0.9809 | 0.9803 | 5400 |

MoCo is slightly ahead of ImageNet RGB under the same seed and epoch budget.
Both live configs use `num_workers: 0` on Windows.

See also `SUMMARY.md` and `report/REPORT.md`.
