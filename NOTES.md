# Notes

Design notes. Sources: TorchGeo docs/tutorials and paper, Corley et al. (CVPRW 2024) on RS pretrained-model evaluation, TerraTorch / Prithvi EuroSAT demos.

## EO benchmark habits that matter here

1. **Fixed splits** — TorchGeo EuroSAT uses Neumann et al. splits, not random file shuffles. Random splits can leak nearby tiles into val/test.
2. **Uncertainty** — TorchGeo paper reports mean ± std over seeds. This repo starts with one seed; multi-seed is a follow-up.
3. **Weight regimes** — ImageNet RGB vs Sentinel-2 MoCo/SeCo is a common EO transfer comparison.
4. **Preprocessing** — resize/normalization move the numbers (Corley et al.). Keep transforms explicit and matched across runs.
5. **Larger FMs** — Prithvi / TerraTorch need band subsetting, 64→224 resize, and more deps. Optional later, not required for a first baseline.

## Dataset choice

| Dataset | Size | Why |
|---|---|---|
| **EuroSAT100** | ~100 patches | Smoke / pipeline check |
| **EuroSAT** | 27k × 64×64 Sentinel-2 | Light, standard land-cover benchmark |
| BigEarthNet / SSL4EO | much larger | Heavier; better as a later scale-up |

## Band order caveat

TorchGeo `EuroSAT.BAND_SETS['all']` ends with **B8A**.
SSL4EO / `ResNet18_Weights.SENTINEL2_ALL_MOCO` expects **B8A after B08**.

This repo’s `bands: all` uses the MoCo order (`S2_MOCO_BANDS` in `data.py`).
Use `bands: eurosat_native` only if you intentionally want the dataset’s native order.

## Out of scope for now

- Agentic EO workflows
- Full Prithvi / Clay fine-tune
- SAR fusion
- Heavy Lightning / Hydra stacks
