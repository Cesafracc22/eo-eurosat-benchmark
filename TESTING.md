# Testing roadmap

Run lightest checks first; each phase unlocks the next.

Target GPU: RTX 2060 (~12GB VRAM). CPU is fine for smoke; prefer GPU for Phase 3b.

Phase 3b batch sizes (12GB): `imagenet_rgb` → 256; `sentinel2_moco` (13-band) → 128 (drop to 96 if OOM). Keep `num_workers: 0` on Windows.

---

## Phase 0 — Environment (done when smoke already ran)

| Check | How | Pass |
|---|---|---|
| venv + deps | `pip install -r requirements.txt` | import torch, torchgeo, sklearn |
| CUDA | `python -c "import torch; print(torch.cuda.is_available())"` | `False` on this laptop is OK |
| Smoke already green | `results/smoke_eurosat100/metrics.json` exists | pipeline boots end-to-end |

---

## Phase 1 — CPU smoke matrix (this laptop)

Goal: prove data loading, band modes, and weight paths without long waits.

| # | Run | Config / command | Est. time (CPU) | Pass criteria |
|---|---|---|---|---|
| 1.1 | RGB + ImageNet | `configs/smoke_eurosat100.yaml` | ~1–5 min | finishes; writes `metrics.json` |
| 1.2 | MSI + random init | see config below | ~2–8 min | finishes; `in_channels=13` in checkpoint cfg |
| 1.3 | Evaluate script | `python scripts/evaluate.py --checkpoint results/smoke_eurosat100/best.pt` | <1 min | prints accuracy / macro-F1; writes `test_metrics.json` |
| 1.4 | Reproducibility | re-run 1.1 with same seed | ~same | same `history.json` train_loss (within float noise) |

### Config for 1.2 (create if missing)

`configs/smoke_eurosat100_msi.yaml`:

```yaml
experiment_name: smoke_eurosat100_msi
dataset: eurosat100
bands: all
weights: none
model: resnet18
data_root: data
download: true
output_dir: results/smoke_eurosat100_msi
seed: 42
batch_size: 4
num_workers: 0
epochs: 1
lr: 0.001
weight_decay: 0.0001
early_stopping_patience: 1
```

Skip MoCo download on CPU for now (large weight file + slower MSI forward). Cover MoCo in Phase 2/3.

---

## Phase 2 — MoCo path check (still small data)

Goal: verify TorchGeo Sentinel-2 weights load and train one step on EuroSAT100.

| # | Run | Notes | Est. time (CPU) | Pass criteria |
|---|---|---|---|---|
| 2.1 | EuroSAT100 + MoCo | copy smoke config: `bands: all`, `weights: sentinel2_moco`, `batch_size: 2`, `epochs: 1` | first run: download weights + ~5–20 min | no shape errors; checkpoint saved |
| 2.2 | Band-order sanity | if loss is NaN or crash on conv1 | — | confirm `S2_MOCO_BANDS` order (NOTES.md); do not use `eurosat_native` with MoCo |

If 2.1 OOMs or is too slow: keep `batch_size: 1`, `epochs: 1`, stop after proving one forward/backward (even abort after epoch 1).

---

## Phase 3 — Full EuroSAT baselines

Goal: real benchmark numbers. Prefer **GPU**. On CPU use the short profile first.

### 3a — CPU short profile (optional, this laptop)

Edit or copy `imagenet_rgb.yaml`:

- `epochs: 3`
- `batch_size: 16`
- `num_workers: 0`
- `output_dir: results/imagenet_rgb_cpu_short`

Expect rough, not paper-grade metrics. Useful only to stress full dataset I/O.

### 3b — GPU full profile (target)

Configs are tuned for ~12GB VRAM: RGB `batch_size: 256`, MoCo MSI `batch_size: 128`. Train reads YAML at process start — editing the file before launch is enough.

| # | Run | Config | Est. time (GPU) | Pass / sanity |
|---|---|---|---|---|
| 3.1 | ImageNet RGB | `configs/imagenet_rgb.yaml` | ~15–40 min | test acc typically ≫ random (≫0.1); often >0.85 with enough epochs |
| 3.2 | Sentinel-2 MoCo | `configs/sentinel2_moco.yaml` | ~30–90 min | completes; macro-F1 in `metrics.json` |
| 3.3 | Side-by-side | compare both `metrics.json` | — | same seed, same epochs budget; document both numbers in `results/` |

Do **not** treat Phase 3a CPU numbers as final comparisons. Optional later: AMP (`torch.cuda.amp`) fp16 to stretch VRAM further if needed.

---

## Phase 4 — Hardening (after baselines)

| # | Item | Why |
|---|---|---|
| 4.1 | Commit final `metrics.json` (+ confusion plot if added) | reproducible report |
| 4.2 | Second seed (`seed: 43`) on GPU | mean ± spread |
| 4.3 | Optional few-shot or GFM probe | only if time left |

---

## Problem playbook

### Install / import

| Symptom | Likely cause | Fix |
|---|---|---|
| `torchgeo` / `rasterio` import fails | incomplete install | recreate venv; `pip install -r requirements.txt` |
| Python 3.13 wheel issues | rare package gaps | use Python 3.11/3.12 venv |
| Very large `torch` with CUDA on CPU laptop | wrong wheel | install CPU torch from pytorch.org, then rest of requirements |

### Data download

| Symptom | Likely cause | Fix |
|---|---|---|
| Hang / checksum error on EuroSAT | network or partial zip | delete `data/EuroSAT*.zip` and split txts; rerun with `download: true` |
| `DatasetNotFoundError` | `download: false` or wrong `data_root` | set `data_root: data`, `download: true` |
| Disk full | full MSI EuroSAT zip | free space (~2GB+ headroom); keep only EuroSAT100 until Phase 3 |

### Training crashes

| Symptom | Likely cause | Fix |
|---|---|---|
| `in_channels` / Conv2d size mismatch | RGB weights with MSI or vice versa | match `bands` ↔ `weights` (rgb+imagenet, all+sentinel2_moco/none) |
| MoCo load assert on `fc` | timm / torchgeo version drift | pin `torchgeo==0.10.1`; recreate classifier via `num_classes=` |
| NaN loss | bad normalization / extreme MSI values | lower lr; check band order; try `weights: none` smoke first |
| Windows `num_workers` hang | multiprocessing | set `num_workers: 0` |
| RAM spike | batch too large on MSI | halve `batch_size` |

### Slow CPU runs

| Symptom | Fix |
|---|---|
| Epoch takes forever on full EuroSAT | stay on EuroSAT100 for debug; use GPU for Phase 3b |
| Dataloader bottleneck | `num_workers: 0` on Windows; smaller `batch_size` |

### Results look “wrong”

| Symptom | Interpretation | Action |
|---|---|---|
| Smoke test acc ~0.1–0.3 | expected (tiny data, 1–2 epochs) | do not tune on smoke |
| Full RGB ≪ published ~95%+ | undertrained / CPU short / lr | run full epochs on GPU before comparing papers |
| MoCo ≪ ImageNet | possible band-order or undertrain | verify `S2_MOCO_BANDS`; equalize epochs; check `history.json` |

### Git hygiene

- Do **not** commit `data/`, `*.pt`, or huge zips (already gitignored).
- Commit `metrics.json` only for intentional final runs.
- Smoke outputs can stay local.

---

## Suggested order on this laptop (today)

1. Phase 1.2 MSI smoke (`weights: none`)
2. Phase 1.3 evaluate script
3. Phase 1.4 quick seed rerun (optional)
4. Phase 2.1 MoCo on EuroSAT100 **only if** download + time OK
5. Stop. Queue Phase 3b for a GPU machine

## Done definition

- [x] Phase 1 green on CPU  
- [x] Phase 2 MoCo loads (even 1 epoch on EuroSAT100)  
- [x] Phase 3b both full baselines on GPU with `metrics.json`  
- [x] Short note in `results/` comparing the two test scores (`results/SUMMARY.md`) 
