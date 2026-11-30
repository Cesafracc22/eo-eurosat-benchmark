#!/usr/bin/env python3
"""Build report figures for EuroSAT MoCo vs ImageNet baselines.

Writes PNGs to results/report/figures/ and results/report/REPORT.md.

Usage:
  .venv\\Scripts\\python.exe scripts/make_report_figures.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import Normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eo_bench.data import S2_MOCO_BANDS, build_dataloaders, build_datasets
from eo_bench.models import build_model

# B04, B03, B02 indices in S2_MOCO_BANDS training order
RGB_IDX = (
    S2_MOCO_BANDS.index("B04"),
    S2_MOCO_BANDS.index("B03"),
    S2_MOCO_BANDS.index("B02"),
)

MOCO_CKPT = ROOT / "results" / "sentinel2_moco" / "best.pt"
MOCO_METRICS = ROOT / "results" / "sentinel2_moco" / "test_metrics.json"
IMAGENET_METRICS = ROOT / "results" / "imagenet_rgb" / "test_metrics.json"
OUT_DIR = ROOT / "results" / "report" / "figures"
REPORT_PATH = ROOT / "results" / "report" / "REPORT.md"

CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]

SHORT = {
    "AnnualCrop": "AnnCrop",
    "Forest": "Forest",
    "HerbaceousVegetation": "HerbVeg",
    "Highway": "Highway",
    "Industrial": "Indust",
    "Pasture": "Pasture",
    "PermanentCrop": "PermCrop",
    "Residential": "Resid",
    "River": "River",
    "SeaLake": "SeaLake",
}


def load_metrics(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def tensor_to_rgb(img: torch.Tensor) -> np.ndarray:
    """MSI tensor (C,H,W) -> display RGB uint8 via percentile stretch."""
    rgb = img[list(RGB_IDX)].detach().cpu().float().numpy()
    # TorchGeo EuroSAT.plot style: clip /3000 then percentile-ish stretch
    rgb = np.clip(rgb / 3000.0, 0.0, 1.0)
    out = np.empty_like(rgb)
    for c in range(3):
        band = rgb[c]
        lo, hi = np.percentile(band, (2, 98))
        if hi <= lo:
            out[c] = band
        else:
            out[c] = np.clip((band - lo) / (hi - lo), 0.0, 1.0)
    return np.transpose(out, (1, 2, 0))


@torch.no_grad()
def collect_predictions(
    ckpt_path: Path,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> dict:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(
        name=ckpt["cfg"].get("model", "resnet18"),
        in_channels=int(ckpt["in_channels"]),
        num_classes=int(ckpt["num_classes"]),
        weights="none",
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    class_names = list(ckpt.get("class_names") or CLASS_NAMES)

    records: list[dict] = []
    idx = 0
    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"]
        logits = model(images)
        preds = logits.argmax(dim=1).cpu()
        probs = torch.softmax(logits, dim=1).cpu()
        for i in range(images.size(0)):
            y = int(labels[i])
            p = int(preds[i])
            records.append(
                {
                    "index": idx,
                    "image": images[i].cpu(),
                    "y_true": y,
                    "y_pred": p,
                    "prob": float(probs[i, p]),
                    "correct": y == p,
                }
            )
            idx += 1

    return {"records": records, "class_names": class_names}


def save_fig(fig: plt.Figure, name: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)
    return path


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], title: str, fname: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(cm, cmap="Blues", norm=Normalize(vmin=0, vmax=cm.max()))
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels([SHORT[c] for c in class_names], rotation=45, ha="right")
    ax.set_yticklabels([SHORT[c] for c in class_names])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            color = "white" if val > cm.max() * 0.55 else "black"
            ax.text(j, i, str(val), ha="center", va="center", fontsize=7, color=color)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save_fig(fig, fname)


def plot_per_class_f1(metrics: dict, class_names: list[str], title: str, fname: str) -> None:
    f1s = [metrics["per_class"][c]["f1-score"] for c in class_names]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = plt.cm.viridis(np.linspace(0.2, 0.85, len(class_names)))
    bars = ax.bar([SHORT[c] for c in class_names], f1s, color=colors)
    ax.set_ylim(0.92, 1.005)
    ax.set_ylabel("F1-score")
    ax.set_title(title)
    ax.axhline(metrics["macro_f1"], color="tomato", ls="--", lw=1.2, label=f"macro F1={metrics['macro_f1']:.4f}")
    ax.legend(loc="lower right")
    for bar, v in zip(bars, f1s):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.001, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    plt.xticks(rotation=35, ha="right")
    save_fig(fig, fname)


def _grid_panel(
    samples: list[dict],
    class_names: list[str],
    title: str,
    fname: str,
    show_pred: bool,
    ncols: int = 4,
) -> None:
    n = len(samples)
    if n == 0:
        return
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.4, nrows * 2.6))
    axes = np.atleast_1d(axes).ravel()
    for ax, s in zip(axes, samples):
        ax.imshow(tensor_to_rgb(s["image"]))
        true_n = class_names[s["y_true"]]
        if show_pred:
            pred_n = class_names[s["y_pred"]]
            color = "darkgreen" if s["correct"] else "crimson"
            ax.set_title(f"T: {SHORT[true_n]}\nP: {SHORT[pred_n]} ({s['prob']:.2f})", fontsize=8, color=color)
        else:
            ax.set_title(f"{SHORT[true_n]} ({s['prob']:.2f})", fontsize=8, color="darkgreen")
        ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(title, fontsize=12, y=1.01)
    fig.tight_layout()
    save_fig(fig, fname)


def select_diverse_correct(records: list[dict], per_class: int = 1, seed: int = 42) -> list[dict]:
    rng = np.random.default_rng(seed)
    by_cls: dict[int, list[dict]] = defaultdict(list)
    for r in records:
        if r["correct"]:
            by_cls[r["y_true"]].append(r)
    chosen: list[dict] = []
    for c in range(10):
        pool = by_cls.get(c, [])
        if not pool:
            continue
        # prefer high-confidence examples
        pool = sorted(pool, key=lambda x: -x["prob"])
        top = pool[: max(per_class * 5, per_class)]
        idx = rng.choice(len(top), size=min(per_class, len(top)), replace=False)
        for i in idx:
            chosen.append(top[int(i)])
    return chosen


def select_mistakes(records: list[dict], n: int = 12, seed: int = 0) -> list[dict]:
    wrong = [r for r in records if not r["correct"]]
    # diversify by (true, pred) pair
    by_pair: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for r in wrong:
        by_pair[(r["y_true"], r["y_pred"])].append(r)
    pairs = sorted(by_pair.keys(), key=lambda k: -len(by_pair[k]))
    rng = np.random.default_rng(seed)
    chosen: list[dict] = []
    for pair in pairs:
        pool = by_pair[pair]
        chosen.append(pool[int(rng.integers(0, len(pool)))])
        if len(chosen) >= n:
            break
    # fill if needed
    if len(chosen) < n:
        rest = [r for r in wrong if r not in chosen]
        rng.shuffle(rest)
        chosen.extend(rest[: n - len(chosen)])
    return chosen[:n]


def select_pair_mistakes(
    records: list[dict], true_cls: int, pred_cls: int | None = None, n: int = 8
) -> list[dict]:
    out = []
    for r in records:
        if r["correct"]:
            continue
        if r["y_true"] != true_cls:
            continue
        if pred_cls is not None and r["y_pred"] != pred_cls:
            continue
        out.append(r)
    out = sorted(out, key=lambda x: -x["prob"])
    return out[:n]


def plot_comparison_f1(moco: dict, imagenet: dict, class_names: list[str], fname: str) -> None:
    x = np.arange(len(class_names))
    w = 0.38
    f1_m = [moco["per_class"][c]["f1-score"] for c in class_names]
    f1_i = [imagenet["per_class"][c]["f1-score"] for c in class_names]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(x - w / 2, f1_i, w, label="ImageNet RGB", color="#4C78A8")
    ax.bar(x + w / 2, f1_m, w, label="Sentinel-2 MoCo", color="#F58518")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[c] for c in class_names], rotation=35, ha="right")
    ax.set_ylim(0.92, 1.005)
    ax.set_ylabel("F1-score")
    ax.set_title("Per-class F1: ImageNet RGB vs Sentinel-2 MoCo (test)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    save_fig(fig, fname)


def plot_overall_comparison(moco: dict, imagenet: dict, fname: str) -> None:
    metrics = ["accuracy", "macro_f1", "weighted_f1"]
    labels = ["Accuracy", "Macro F1", "Weighted F1"]
    x = np.arange(len(metrics))
    w = 0.35
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.bar(x - w / 2, [imagenet[m] for m in metrics], w, label="ImageNet RGB", color="#4C78A8")
    ax.bar(x + w / 2, [moco[m] for m in metrics], w, label="Sentinel-2 MoCo", color="#F58518")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.96, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Test metrics comparison")
    ax.legend()
    for i, m in enumerate(metrics):
        ax.text(i - w / 2, imagenet[m] + 0.0008, f"{imagenet[m]:.3f}", ha="center", fontsize=8)
        ax.text(i + w / 2, moco[m] + 0.0008, f"{moco[m]:.3f}", ha="center", fontsize=8)
    save_fig(fig, fname)


def plot_error_heatmap_offdiag(cm: np.ndarray, class_names: list[str], fname: str) -> None:
    off = cm.astype(float).copy()
    np.fill_diagonal(off, 0)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(off, cmap="Reds")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels([SHORT[c] for c in class_names], rotation=45, ha="right")
    ax.set_yticklabels([SHORT[c] for c in class_names])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("MoCo off-diagonal confusions (errors only)")
    for i in range(off.shape[0]):
        for j in range(off.shape[1]):
            val = int(off[i, j])
            if val == 0:
                continue
            ax.text(j, i, str(val), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save_fig(fig, fname)


def top_confusion_pairs(cm: np.ndarray, class_names: list[str], k: int = 8) -> list[tuple]:
    pairs = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i == j:
                continue
            if cm[i, j] > 0:
                pairs.append((int(cm[i, j]), class_names[i], class_names[j], i, j))
    pairs.sort(reverse=True)
    return pairs[:k]


def write_report(
    moco: dict,
    imagenet: dict,
    class_names: list[str],
    figure_names: list[str],
    pairs: list[tuple],
) -> None:
    lines = [
        "# EuroSAT baselines — ResNet-18",
        "",
        "## Setup",
        "",
        "- **Dataset**: full EuroSAT (13 Sentinel-2 MSI bands, 10 land-cover classes).",
        "- **Split**: TorchGeo / Neumann et al. train/val/test (fixed geographic splits; test n = 5400).",
        "- **Models**: ResNet-18 fine-tune, seed 42, max 15 epochs, early stopping patience 5.",
        "  - `imagenet_rgb`: ImageNet weights, RGB bands (`B04,B03,B02`), batch 64.",
        "  - `sentinel2_moco`: SSL4EO Sentinel-2 MoCo weights (13 channels, `S2_MOCO_BANDS` order), batch 128.",
        "- Figures use checkpoint `results/sentinel2_moco/best.pt`.",
        "",
        "## Test metrics",
        "",
        "| Experiment | Accuracy | Macro F1 | Weighted F1 |",
        "|---|---:|---:|---:|",
        f"| ImageNet RGB | {imagenet['accuracy']:.4f} | {imagenet['macro_f1']:.4f} | {imagenet['weighted_f1']:.4f} |",
        f"| Sentinel-2 MoCo | {moco['accuracy']:.4f} | {moco['macro_f1']:.4f} | {moco['weighted_f1']:.4f} |",
        "",
        "MoCo is ~0.8 pp higher on accuracy and macro-F1 than ImageNet RGB.",
        "",
        "### Per-class F1 (MoCo)",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for c in class_names:
        pc = moco["per_class"][c]
        lines.append(
            f"| {c} | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1-score']:.4f} | {int(pc['support'])} |"
        )

    lines += [
        "",
        "## Figures",
        "",
        "Files in `results/report/figures/`.",
        "",
    ]
    for name in figure_names:
        lines.append(f"- `{name}`")

    lines += [
        "",
        "## Error notes (MoCo)",
        "",
        "Overall accuracy ~98.1%. Remaining errors sit on spectrally similar classes:",
        "",
    ]
    for count, true_c, pred_c, _, _ in pairs[:6]:
        lines.append(f"- **{true_c} → {pred_c}**: {count} samples")

    lines += [
        "",
        "Main patterns:",
        "",
        "1. **Crops**: `PermanentCrop` ↔ `HerbaceousVegetation` / `AnnualCrop` — similar vegetation texture at 10–20 m.",
        "2. **Pasture vs herbaceous**: both low-structure vegetated cover.",
        "3. **Built-up**: `Highway` ↔ `Industrial` / `Residential` — asphalt, roofs, urban edge.",
        "4. Homogeneous classes (`SeaLake`, `Forest`) stay near-perfect (F1 > 0.99).",
        "",
        "## Artifacts",
        "",
        f"- Figures: `{OUT_DIR.relative_to(ROOT).as_posix()}/`",
        "- Metrics: `results/sentinel2_moco/test_metrics.json`, `results/imagenet_rgb/test_metrics.json`",
        "- Script: `scripts/make_report_figures.py`",
        "",
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", REPORT_PATH)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    moco_metrics = load_metrics(MOCO_METRICS)
    imagenet_metrics = load_metrics(IMAGENET_METRICS)
    class_names = CLASS_NAMES
    cm = np.array(moco_metrics["confusion_matrix"])

    datasets = build_datasets(
        root=str(ROOT / "data"),
        name="eurosat",
        bands="all",
        download=True,
    )
    loaders = build_dataloaders(datasets, batch_size=128, num_workers=0)
    print("running inference on test set…")
    pred = collect_predictions(MOCO_CKPT, loaders["test"], device)
    records = pred["records"]
    class_names = pred["class_names"] or CLASS_NAMES
    n_ok = sum(1 for r in records if r["correct"])
    print(f"test: {n_ok}/{len(records)} correct ({n_ok / len(records):.4f})")

    figure_names: list[str] = []

    # 1 confusion matrix
    plot_confusion_matrix(
        cm, class_names, "Sentinel-2 MoCo — confusion matrix (test)", "01_confusion_matrix_moco.png"
    )
    figure_names.append("01_confusion_matrix_moco.png")

    # 2 off-diagonal
    plot_error_heatmap_offdiag(cm, class_names, "02_confusion_offdiag_moco.png")
    figure_names.append("02_confusion_offdiag_moco.png")

    # 3 per-class F1
    plot_per_class_f1(
        moco_metrics, class_names, "Sentinel-2 MoCo — per-class F1 (test)", "03_per_class_f1_moco.png"
    )
    figure_names.append("03_per_class_f1_moco.png")

    # 4 overall comparison
    plot_overall_comparison(moco_metrics, imagenet_metrics, "04_overall_metrics_comparison.png")
    figure_names.append("04_overall_metrics_comparison.png")

    # 5 F1 comparison
    plot_comparison_f1(moco_metrics, imagenet_metrics, class_names, "05_per_class_f1_comparison.png")
    figure_names.append("05_per_class_f1_comparison.png")

    # 6 correct grid (1 per class = 10)
    correct = select_diverse_correct(records, per_class=1, seed=42)
    _grid_panel(
        correct,
        class_names,
        "MoCo — correct predictions (1 per class)",
        "06_correct_one_per_class.png",
        show_pred=False,
        ncols=5,
    )
    figure_names.append("06_correct_one_per_class.png")

    # 7 correct grid 2 per class
    correct2 = select_diverse_correct(records, per_class=2, seed=7)
    _grid_panel(
        correct2,
        class_names,
        "MoCo — correct predictions (2 per class)",
        "07_correct_two_per_class.png",
        show_pred=False,
        ncols=5,
    )
    figure_names.append("07_correct_two_per_class.png")

    # 8 mistakes grid
    mistakes = select_mistakes(records, n=12, seed=1)
    _grid_panel(
        mistakes,
        class_names,
        "MoCo — test errors (true vs pred)",
        "08_mistakes_grid.png",
        show_pred=True,
        ncols=4,
    )
    figure_names.append("08_mistakes_grid.png")

    # 9 crop confusions: PermanentCrop / AnnualCrop / Herbaceous
    crop_ids = {
        class_names.index("PermanentCrop"),
        class_names.index("AnnualCrop"),
        class_names.index("HerbaceousVegetation"),
    }
    crop_mistakes = [
        r
        for r in records
        if (not r["correct"]) and (r["y_true"] in crop_ids or r["y_pred"] in crop_ids)
    ]
    crop_mistakes = sorted(crop_mistakes, key=lambda x: -x["prob"])[:12]
    _grid_panel(
        crop_mistakes,
        class_names,
        "MoCo — crop / vegetation confusions",
        "09_mistakes_crop_vegetation.png",
        show_pred=True,
        ncols=4,
    )
    figure_names.append("09_mistakes_crop_vegetation.png")

    # 10 Pasture -> HerbaceousVegetation (+ reverse)
    pasture = class_names.index("Pasture")
    herb = class_names.index("HerbaceousVegetation")
    pair_ab = select_pair_mistakes(records, pasture, herb, n=4)
    pair_ba = select_pair_mistakes(records, herb, pasture, n=4)
    pair_samples = pair_ab + pair_ba
    if len(pair_samples) < 8:
        # fill with any Pasture mistakes
        extra = [r for r in records if (not r["correct"]) and r["y_true"] == pasture and r not in pair_samples]
        pair_samples.extend(extra[: 8 - len(pair_samples)])
    _grid_panel(
        pair_samples[:8],
        class_names,
        "MoCo — Pasture ↔ HerbaceousVegetation",
        "10_mistakes_pasture_herbaceous.png",
        show_pred=True,
        ncols=4,
    )
    figure_names.append("10_mistakes_pasture_herbaceous.png")

    pairs = top_confusion_pairs(cm, class_names, k=10)
    write_report(moco_metrics, imagenet_metrics, class_names, figure_names, pairs)
    print("done.", len(figure_names), "figures")


if __name__ == "__main__":
    main()
