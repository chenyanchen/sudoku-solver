"""Train the Digit CNN: every cell of a warped grid, blank or a symbol, from raw pixels.

A sample is a whole grid (scripts/digit_augment.py), because the model compares a
cell with the rest of its grid (backend/cv/digit_cnn_arch.py).
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts._paths import (
    DEFAULT_CORNERS, SOURCES, SOURCE_IMAGES, TRAIN_SOURCES, load_corner_labels, repo_relative, resolve_image_path,
)
from scripts._provenance import file_sha256, git_state
from scripts._resume import Progress
from scripts._tracking import use_repo_mlruns

from scripts.digit_augment import IGNORED, GridSample, augmented, cells_of, padded_warp

from backend.cv.digit_cnn_arch import create_model

import mlflow


LABEL_SMOOTHING = 0.05


def _import_torch():
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, Dataset

        return torch, nn, DataLoader, Dataset
    except Exception as exc:  # pragma: no cover - env dependent
        raise RuntimeError(
            "PyTorch is required. Install ML stack first: uv sync --extra ml"
        ) from exc


class GridDataset:
    """(cells, labels) of whole grids: `repeats` augmented copies of each, or each as it is."""

    def __init__(self, samples: list[GridSample], repeats: int = 0):
        self.samples = samples
        self.repeats = repeats

    def __len__(self) -> int:
        return len(self.samples) * max(1, self.repeats)

    def __getitem__(self, index: int):
        torch, _, _, _ = _import_torch()
        sample = self.samples[index % len(self.samples)]
        if self.repeats:
            rng = np.random.default_rng(int(torch.randint(2**62, ())))  # torch seeds each worker
            other = self.samples[rng.integers(len(self.samples))].warp
            cells, labels = augmented(sample, other, rng)
        else:
            cells, labels = cells_of(sample), sample.labels.astype(np.int64).ravel()
        return torch.from_numpy(np.ascontiguousarray(cells)), torch.from_numpy(labels)


class SizeBatches:
    """Batches of about `cells` cells, each of grids of one size: 9x9 and 16x16 train one model.

    When shuffling, every size gets as many cells in an epoch as the one with the
    fewest, drawn anew each time: there are far more synthetic 16x16 grids than
    real 9x9 ones, and it is the 9x9 that people send.
    """

    def __init__(self, samples: list[GridSample], repeats: int, cells: int, shuffle: bool = False):
        self.shuffle = shuffle
        by_size: dict[int, list[int]] = {}
        for index in range(len(samples) * repeats):
            by_size.setdefault(samples[index % len(samples)].labels.size, []).append(index)
        fewest = min(len(indices) * size for size, indices in by_size.items())
        self.groups = [
            (indices, max(1, cells // size), min(len(indices), round(fewest / size)) if shuffle else len(indices))
            for size, indices in by_size.items()
        ]

    def __len__(self) -> int:
        return sum(-(-count // batch) for _, batch, count in self.groups)

    def __iter__(self):
        batches = []
        for indices, batch, count in self.groups:
            if self.shuffle:
                indices = random.sample(indices, count)
            batches += [indices[i : i + batch] for i in range(0, len(indices), batch)]
        if self.shuffle:
            random.shuffle(batches)
        return iter(batches)


def _one_thread(_: int) -> None:
    cv2.setNumThreads(1)


def build_samples(labels_path: Path, corners_path: Path = DEFAULT_CORNERS) -> list[GridSample]:
    """Grids warped from the reviewed corners, with some of their surroundings."""
    corners_by_name = load_corner_labels(corners_path)
    samples = []
    for image_name, grid in json.loads(labels_path.read_text(encoding="utf-8")).items():
        image_path = resolve_image_path(image_name, labels_path)
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Image not found or unreadable: {image_path}")
        corners = corners_by_name.get(image_path.name)
        if corners is None:
            raise ValueError(f"Missing ground-truth corners for {image_name}")
        warp = padded_warp(image, corners * [image.shape[1], image.shape[0]], len(grid))
        samples.append(GridSample(warp, np.array(grid), json.dumps(grid)))
    return samples


def source_samples(source: str) -> dict[str, GridSample]:
    """image -> grid of data/sources/<source>.json, warped from its labeled corners."""
    samples = {}
    for name, label in json.loads((SOURCES / f"{source}.json").read_text()).items():
        image = cv2.imread(str(SOURCE_IMAGES / source / name))
        if image is None:
            raise FileNotFoundError(f"{source}/{name}: pull assets/{SOURCE_IMAGES.name} with scripts/sync_data.py")
        grid = [[int(v) for v in row] for row in label["givens"]]
        warp = padded_warp(image, np.float32(label["corners"]) * image.shape[1::-1], len(grid))
        samples[f"{source}/{name}"] = GridSample(warp, np.array(grid), json.dumps(grid))
    return samples


def grouped_split(
    samples: list[GridSample], val_ratio: float, seed: int
) -> tuple[list[GridSample], list[GridSample]]:
    """Keep all images of a puzzle in one split."""
    sources = sorted({sample.source for sample in samples})
    if not 0 < val_ratio < 1 or len(sources) < 2:
        raise ValueError("Need at least two puzzles and 0 < val_ratio < 1")
    random.Random(seed).shuffle(sources)
    val_count = min(len(sources) - 1, max(1, round(len(sources) * val_ratio)))
    val_sources = set(sources[:val_count])
    return (
        [sample for sample in samples if sample.source not in val_sources],
        [sample for sample in samples if sample.source in val_sources],
    )


def compute_metrics(logits, labels, num_classes: int = 10):
    torch, _, _, _ = _import_torch()

    preds = torch.argmax(logits, dim=1)
    acc = (preds == labels).float().mean().item()

    # Symbol-only macro F1 for labels 1..num_classes-1
    f1_scores = []
    per_digit_f1: dict[str, float] = {}
    for cls in range(1, num_classes):
        tp = ((preds == cls) & (labels == cls)).sum().item()
        fp = ((preds == cls) & (labels != cls)).sum().item()
        fn = ((preds != cls) & (labels == cls)).sum().item()

        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        f1_scores.append(f1)
        per_digit_f1[str(cls)] = float(f1)

    macro_f1_digits = float(np.mean(f1_scores)) if f1_scores else 0.0

    blank_tp = ((preds == 0) & (labels == 0)).sum().item()
    blank_fp = ((preds == 0) & (labels != 0)).sum().item()
    blank_precision = blank_tp / (blank_tp + blank_fp + 1e-8)

    # Confusion matrix: confusion[true][pred] = count.
    confusion: list[list[int]] = [[0] * num_classes for _ in range(num_classes)]
    for t, p in zip(labels.tolist(), preds.tolist()):
        confusion[int(t)][int(p)] += 1

    return {
        "accuracy": acc,
        "macro_f1_digits": macro_f1_digits,
        "blank_precision": float(blank_precision),
        "per_digit_f1": per_digit_f1,
        "confusion": confusion,
    }


def class_weights(samples: list[GridSample], num_classes: int = 10) -> np.ndarray:
    """Rarer symbols count more, by the square root of how much rarer; the mean is 1."""
    counts = np.bincount(np.concatenate([s.labels.ravel() for s in samples]), minlength=num_classes)
    weights = 1 / np.sqrt(np.maximum(counts, 1))
    return (weights / weights.mean()).astype(np.float32)


def evaluate(model, data_loader, device, num_classes: int = 10):
    torch, nn, _, _ = _import_torch()

    model.eval()
    all_logits, all_labels, exact, grids = [], [], 0, 0
    with torch.no_grad():
        for cells, labels in data_loader:
            logits = model.read_grids(cells.flatten(0, 1).to(device), len(cells)).cpu()
            right = logits.argmax(1).view(labels.shape) == labels
            exact += int(right.all(1).sum())
            grids += len(cells)
            all_logits.append(logits)
            all_labels.append(labels.flatten())
    logits, labels = torch.cat(all_logits), torch.cat(all_labels)
    return {
        **compute_metrics(logits, labels, num_classes),
        "loss": float(nn.functional.cross_entropy(logits, labels)),
        "grid_exact": exact / max(1, grids),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Digit CNN")
    parser.add_argument(
        "--labels",
        type=Path,
        default=REPO_ROOT / "data" / "labels" / "sudoku_labels.json",
        help="JSON path: image -> 9x9 grid labels",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-cells", type=int, default=648, help="Cells per step: 8 grids of 9x9")
    parser.add_argument("--repeats", type=int, default=4, help="Augmented copies of each grid per epoch")
    parser.add_argument("--workers", type=int, default=2, help="Processes that augment")
    parser.add_argument("--lr", type=float, default=4e-3, help="Highest learning rate of the one-cycle schedule")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="Mixed precision, on CUDA only")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--arch", default="grid_gray_16-p-32-32-p-64-64-p-128-128",
        help="grid_gray_<widths> or grid_bgr_<widths> (see digit_cnn_arch)",
    )
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument("--version", type=str, default="1.0.0")
    parser.add_argument("--state", type=Path, help="Kept after each epoch; if it exists, training goes on from it")
    parser.add_argument(
        "--allow-dirty", action="store_true",
        help="Train with uncommitted changes; the diff is logged as git_diff.patch",
    )
    parser.add_argument(
        "--corners", type=Path, default=DEFAULT_CORNERS,
        help="Reviewed corner CSV; never train on predicted crops",
    )
    parser.add_argument(
        "--extra", nargs=2, action="append", default=[], metavar=("LABELS", "CORNERS"),
        help="Another labeled dataset with its corner CSV, e.g. synthetic 16x16 grids",
    )
    parser.add_argument("--source", nargs="*", default=[], choices=TRAIN_SOURCES, help="Files of data/sources/ to train on too")
    parser.add_argument("--source-repeats", type=int, default=2,
                        help="Augmented copies of their grids per epoch: fewer, or they crowd out what people send")
    parser.add_argument(
        "--num-classes", type=int, default=17,
        help="17: blank, 1-9, and A-G as 10-16. 10 for a model of 9x9 grids only",
    )
    return parser.parse_args()


def main() -> int:
    torch, _, DataLoader, _ = _import_torch()

    args = parse_args()
    # Before OpenCV starts threads: a forked worker that turns them off itself waits forever for ones it does not have.
    cv2.setNumThreads(1)
    git_tags, git_diff = git_state(args.allow_dirty)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # MPS trains the separable tiny nets ~50x faster than CPU (depthwise backward is slow there).
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )

    datasets = [(args.labels, args.corners)] + [(Path(l), Path(c)) for l, c in args.extra]
    samples = [
        sample for labels_path, corners_path in datasets for sample in build_samples(labels_path, corners_path)
    ]
    from_sources = {name: sample for source in args.source for name, sample in source_samples(source).items()}
    samples += from_sources.values()
    if max(sample.labels.max() for sample in samples) >= args.num_classes:
        raise ValueError(f"Labels exceed --num-classes {args.num_classes}")
    train_samples, val_samples = grouped_split(samples, args.val_ratio, args.seed)
    outside = {id(sample) for sample in from_sources.values()}
    copies = [s for s in train_samples for _ in range(args.source_repeats if id(s) in outside else args.repeats)]
    train_loader = DataLoader(
        GridDataset(copies, 1),
        batch_sampler=SizeBatches(copies, 1, args.batch_cells, shuffle=True),
        num_workers=args.workers, persistent_workers=args.workers > 0, worker_init_fn=_one_thread,
    )
    val_loader = DataLoader(GridDataset(val_samples), batch_sampler=SizeBatches(val_samples, 1, args.batch_cells))

    model = create_model(args.arch, num_classes=args.num_classes).to(device)
    criterion = torch.nn.CrossEntropyLoss(
        weight=torch.from_numpy(class_weights(train_samples, args.num_classes)).to(device),
        label_smoothing=LABEL_SMOOTHING, ignore_index=IGNORED,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.lr, total_steps=args.epochs * len(train_loader), pct_start=0.15,
    )

    amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    progress = Progress(args.state, args.seed, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler)

    use_repo_mlruns("sudoku-digit-cnn")
    with mlflow.start_run(run_id=progress.run_id) as run:
        mlflow.log_params({
            "lr": args.lr,
            "batch_cells": args.batch_cells,
            "repeats": args.repeats,
            "epochs": args.epochs,
            "arch": args.arch,
            "version": args.version,
            "weight_decay": args.weight_decay,
            "label_smoothing": LABEL_SMOOTHING,
            "early_stopping_patience": args.patience,
            "val_ratio": args.val_ratio,
            "seed": args.seed,
            "device": device.type,
            "amp": amp,
            "optimizer": "AdamW",
            "scheduler": "OneCycleLR",
            "num_train_samples": len(train_samples),
            "num_val_samples": len(val_samples),
            "crop_source": "ground_truth",
            "split": "puzzle_group",
            "corners": repo_relative(args.corners),
            "num_classes": args.num_classes,
            "extra": json.dumps([[repo_relative(Path(l)), repo_relative(Path(c))] for l, c in args.extra]),
            "sources": " ".join(args.source),
            "source_repeats": args.source_repeats,
        })
        mlflow.set_tags({
            **git_tags,
            "labels_sha256": file_sha256(args.labels),
            "corners_sha256": file_sha256(args.corners),
            **{f"extra{i}_labels_sha256": file_sha256(Path(l)) for i, (l, _) in enumerate(args.extra)},
            **{f"{source}_sha256": file_sha256(SOURCES / f"{source}.json") for source in args.source},
        })
        if git_diff:
            mlflow.log_text(git_diff, "git_diff.patch")
        labels_by_image = {
            name: grid for labels_path, _ in datasets for name, grid in json.loads(labels_path.read_text()).items()
        } | {name: sample.labels.tolist() for name, sample in from_sources.items()}
        val_sources = {sample.source for sample in val_samples}
        mlflow.log_dict({
            "train": [name for name, grid in labels_by_image.items() if json.dumps(grid) not in val_sources],
            "val": [name for name, grid in labels_by_image.items() if json.dumps(grid) in val_sources],
        }, "split.json")

        best_score = progress.kept.get("best_score", -1.0)
        best_state = progress.kept.get("best_state")
        best_confusion: list[list[int]] = progress.kept.get("best_confusion", [])
        epochs_no_improve = progress.kept.get("epochs_no_improve", 0)
        if not progress.epoch:
            progress.save(0, run.info.run_id)

        for epoch in range(progress.epoch + 1, args.epochs + 1):
            epoch_start = time.time()
            model.train()
            train_loss = 0.0

            for cells, labels in train_loader:
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    logits = model.read_grids(cells.flatten(0, 1).to(device), len(cells))
                loss = criterion(logits.float(), labels.flatten().to(device))
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                train_loss += loss.detach()

            train_loss = float(train_loss) / max(1, len(train_loader))
            val_metrics = evaluate(model, val_loader, device, args.num_classes)

            score = (
                0.65 * val_metrics["macro_f1_digits"]
                + 0.20 * val_metrics["blank_precision"]
                + 0.15 * val_metrics["accuracy"]
            )

            # The small val split saturates at 1.0 early; on ties keep the later,
            # lower-LR checkpoint instead of freezing on the first perfect epoch.
            is_best = score >= best_score

            print(
                f"epoch={epoch:03d} train_loss={train_loss:.4f} "
                f"val_loss={val_metrics['loss']:.4f} "
                f"val_acc={val_metrics['accuracy']:.4f} "
                f"val_f1_digits={val_metrics['macro_f1_digits']:.4f} "
                f"val_blank_precision={val_metrics['blank_precision']:.4f} "
                f"grid_exact={val_metrics['grid_exact']:.3f} "
                f"score={score:.4f} ({time.time() - epoch_start:.0f}s)", flush=True,
            )

            current_lr = optimizer.param_groups[0]["lr"]
            epoch_duration = time.time() - epoch_start

            epoch_metrics = {
                "train_loss_epoch": train_loss,
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1_digits"],
                "val_blank_precision": val_metrics["blank_precision"],
                "val_grid_exact": val_metrics["grid_exact"],
                "score": score,
                "lr": current_lr,
                "epoch_duration_sec": epoch_duration,
            }
            for digit, f1_val in val_metrics.get("per_digit_f1", {}).items():
                epoch_metrics[f"f1_digit_{digit}"] = f1_val
            mlflow.log_metrics(epoch_metrics, step=epoch)

            if is_best:
                best_score = score
                best_state = {
                    "state_dict": copy.deepcopy(model.state_dict()),
                    "class_values": list(range(args.num_classes)),
                    "version": args.version,
                    "arch": args.arch,
                    "best_score": best_score,
                }
                best_confusion = val_metrics.get("confusion", [])
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
            progress.save(epoch, run.info.run_id, best_score=best_score, best_state=best_state,
                          best_confusion=best_confusion, epochs_no_improve=epochs_no_improve)

            if epochs_no_improve >= args.patience:
                print(f"Early stop triggered at epoch={epoch}")
                break

        if best_state is None:
            raise RuntimeError("No valid checkpoint produced")

        with tempfile.TemporaryDirectory() as tmpdir:
            pt_path = Path(tmpdir) / f"sudoku_digit_cnn_v{args.version}.pt"
            torch.save(best_state, pt_path)
            mlflow.log_artifact(str(pt_path))

            # Save confusion matrix as PNG artifact
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                fig, ax = plt.subplots(figsize=(8, 8))
                confusion = best_confusion
                im = ax.imshow(confusion, cmap="Blues")
                ax.set_xlabel("Predicted")
                ax.set_ylabel("True")
                ax.set_title("Confusion Matrix (best epoch)")
                ax.set_xticks(range(args.num_classes))
                ax.set_yticks(range(args.num_classes))
                cm_max = max(max(row) for row in confusion) if confusion else 1
                for i in range(args.num_classes):
                    for j in range(args.num_classes):
                        ax.text(j, i, str(confusion[i][j]), ha="center", va="center",
                                color="white" if confusion[i][j] > cm_max / 2 else "black",
                                fontsize=8)
                fig.colorbar(im)
                fig.tight_layout()
                cm_path = Path(tmpdir) / "confusion_matrix.png"
                fig.savefig(cm_path, dpi=100)
                plt.close(fig)
                mlflow.log_artifact(str(cm_path))
            except ImportError:
                pass  # matplotlib not available, skip confusion matrix image

        print(f"Run ID: {run.info.run_id}")
        print(f"Best score: {best_score:.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
