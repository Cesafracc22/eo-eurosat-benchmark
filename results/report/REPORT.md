# EuroSAT baselines — ResNet-18

## Setup

- **Dataset**: full EuroSAT (13 Sentinel-2 MSI bands, 10 land-cover classes).
- **Split**: TorchGeo / Neumann et al. train/val/test (fixed geographic splits; test n = 5400).
- **Models**: ResNet-18 fine-tune, seed 42, max 15 epochs, early stopping patience 5.
  - `imagenet_rgb`: ImageNet weights, RGB bands (`B04,B03,B02`), batch 64.
  - `sentinel2_moco`: SSL4EO Sentinel-2 MoCo weights (13 channels, `S2_MOCO_BANDS` order), batch 128.
- Figures use checkpoint `results/sentinel2_moco/best.pt`.

## Test metrics

| Experiment | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| ImageNet RGB | 0.9728 | 0.9720 | 0.9727 |
| Sentinel-2 MoCo | 0.9809 | 0.9803 | 0.9809 |

MoCo is ~0.8 pp higher on accuracy and macro-F1 than ImageNet RGB.

### Per-class F1 (MoCo)

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| AnnualCrop | 0.9750 | 0.9815 | 0.9783 | 596 |
| Forest | 0.9934 | 0.9951 | 0.9942 | 608 |
| HerbaceousVegetation | 0.9545 | 0.9878 | 0.9708 | 573 |
| Highway | 0.9698 | 0.9698 | 0.9698 | 496 |
| Industrial | 0.9763 | 0.9860 | 0.9811 | 501 |
| Pasture | 0.9921 | 0.9545 | 0.9730 | 396 |
| PermanentCrop | 0.9773 | 0.9591 | 0.9681 | 538 |
| Residential | 0.9909 | 0.9856 | 0.9882 | 554 |
| River | 0.9867 | 0.9811 | 0.9839 | 529 |
| SeaLake | 0.9951 | 0.9967 | 0.9959 | 609 |

## Figures

Files in `results/report/figures/`:

- `01_confusion_matrix_moco.png` — MoCo confusion matrix (test)
- `02_confusion_offdiag_moco.png` — off-diagonal errors only
- `03_per_class_f1_moco.png` — MoCo per-class F1
- `04_overall_metrics_comparison.png` — ImageNet vs MoCo overall scores
- `05_per_class_f1_comparison.png` — ImageNet vs MoCo per-class F1
- `06_correct_one_per_class.png` — one correct prediction per class
- `07_correct_two_per_class.png` — two correct predictions per class
- `08_mistakes_grid.png` — sample errors (true vs pred)
- `09_mistakes_crop_vegetation.png` — crop / vegetation confusions
- `10_mistakes_pasture_herbaceous.png` — Pasture ↔ HerbaceousVegetation

## Error notes (MoCo)

Overall accuracy ~98.1%. Remaining errors sit on spectrally similar classes:

- **PermanentCrop → HerbaceousVegetation**: 10 samples
- **Pasture → HerbaceousVegetation**: 10 samples
- **PermanentCrop → AnnualCrop**: 8 samples
- **Highway → Industrial**: 7 samples
- **AnnualCrop → PermanentCrop**: 6 samples
- **Residential → Industrial**: 5 samples

Main patterns:

1. **Crops**: `PermanentCrop` ↔ `HerbaceousVegetation` / `AnnualCrop` — similar vegetation texture at 10–20 m.
2. **Pasture vs herbaceous**: both low-structure vegetated cover.
3. **Built-up**: `Highway` ↔ `Industrial` / `Residential` — asphalt, roofs, urban edge.
4. Homogeneous classes (`SeaLake`, `Forest`) stay near-perfect (F1 > 0.99).

## Artifacts

- Figures: `results/report/figures/`
- Metrics: `results/sentinel2_moco/test_metrics.json`, `results/imagenet_rgb/test_metrics.json`
- Script: `scripts/make_report_figures.py`
