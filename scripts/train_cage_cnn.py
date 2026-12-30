"""Train the Cage CNN: cages, their sums, and regions of a straightened grid.

Learns from synthetic grids (scripts/synth_cage_cnn_data.py), and from the real
classic grids in data/labels/ that a grid without a variant's rules has no
cages, no sums, and boxes for regions. The few real variants in data/variants/
are for reporting only.

Usage:
    uv run --extra ml python scripts/train_cage_cnn.py --synth data/assets/synth_cage_v1 [--version X.Y.Z]
"""

from __future__ import annotations

import argparse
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

from backend.cv.cage_cnn import warp_with_margin  # noqa: E402
from backend.cv.cage_cnn_arch import MAX_SUM, create_cage_model  # noqa: E402
from backend.solver.backtracking import BOXES  # noqa: E402
from scripts._paths import DEFAULT_CORNERS, SOURCES, TRAIN_SOURCES  # noqa: E402
from scripts._provenance import file_sha256, file_sha256_many, git_state  # noqa: E402
from scripts._resume import Progress  # noqa: E402
from scripts._tracking import use_repo_mlruns  # noqa: E402
from scripts.train_grid_cnn import DEFAULT_LABELS, load_dataset, load_sources, split_dataset  # noqa: E402

SYNTH_VAL_EVERY = 20
REAL_DRAWS, SOURCE_DRAWS = 4, 2  # copies of each real grid per epoch, each with its own corners
CORNER_ERROR = 0.03  # of those, in cells
JITTER = 0.004  # of every grid, anew in each epoch; in halves of the image: 1.2 pixels


def borders(cages: np.ndarray, regions: np.ndarray) -> np.ndarray:
    """(4, n, n) of 0 and 1 in the order of BORDERS; the last column and row have no neighbour (0)."""
    out = np.zeros((4, *cages.shape), np.float32)
    for i, ids in enumerate((cages, regions)):
        out[2 * i, :, :-1] = ids[:, :-1] != ids[:, 1:]
        out[2 * i + 1, :-1] = ids[:-1] != ids[1:]
    return out


def boxes(n: int) -> np.ndarray:
    bh, bw = BOXES[n]
    return np.add.outer(np.arange(n) // bh * (n // bw), np.arange(n) // bw)


def load_synthetic(folder: Path) -> list[tuple]:
    labels = json.loads((folder / "labels.json").read_text())
    return [(folder / "images" / name, borders(np.array(v["cages"]), np.array(v["regions"])), np.array(v["sums"]))
            for name, v in labels.items()]


def load_real(samples, draws: int, rng: np.random.Generator) -> list[tuple]:
    """Classic grids, straightened with corners a little off (none: `draws` 0)."""
    out = []
    for s in samples:
        image = cv2.imread(str(s.path))
        corners = s.corners * [image.shape[1], image.shape[0]]
        cell = np.linalg.norm(corners[1] - corners[0]) / s.size
        for k in range(max(1, draws)):
            off = rng.normal(0, CORNER_ERROR * cell, (4, 2)) if draws else 0
            out.append((warp_with_margin(image, corners + off, s.size),
                        borders(np.zeros((s.size, s.size)), boxes(s.size)), np.zeros((s.size, s.size), int)))
    return out


def loader(items: list[tuple], batch: int, shuffle: bool, workers: int):
    import torch
    from torch.utils.data import DataLoader, Dataset

    class Grids(Dataset):
        def __len__(self):
            return len(items)

        def __getitem__(self, i):
            image, lines, sums = items[i]
            image = cv2.imread(str(image)) if isinstance(image, Path) else image
            return torch.from_numpy(image), torch.from_numpy(lines), torch.from_numpy(sums).long()

    class BySize:
        """Batches of grids of one size, in a new order each epoch."""

        def __iter__(self):
            batches = []
            for n in {item[2].shape[0] for item in items}:
                same = [i for i, item in enumerate(items) if item[2].shape[0] == n]
                if shuffle:
                    random.shuffle(same)
                batches += [same[i:i + batch] for i in range(0, len(same), batch)]
            if shuffle:
                random.shuffle(batches)
            return iter(batches)

        def __len__(self):
            sizes = [item[2].shape[0] for item in items]
            return sum(-(-sizes.count(n) // batch) for n in set(sizes))

    return DataLoader(Grids(), batch_sampler=BySize(), num_workers=workers, persistent_workers=workers > 0, pin_memory=workers > 0)


def augment(images):
    """Slightly other corners, other light, other colours, now and then a dark theme; on the device, a batch at once."""
    import torch
    import torch.nn.functional as F

    n = len(images)
    u = lambda a, b, *shape: torch.rand(n, *(shape or (1, 1, 1)), device=images.device) * (b - a) + a
    # Moved, stretched and turned by a pixel or two, so that no epoch shows the same pixels again.
    flat = torch.eye(2, 3, device=images.device).expand(n, 2, 3)
    x = F.grid_sample(images.permute(0, 3, 1, 2).float(), F.affine_grid(flat + torch.randn_like(flat) * JITTER, (n, 3, *images.shape[1:3]),
                      align_corners=False), padding_mode="reflection", align_corners=False).permute(0, 2, 3, 1)
    x = torch.where(u(0, 1) < 0.1, 255 - x, x)
    x = torch.where(u(0, 1) < 0.3, x.flip(3), x)
    x = (x - 128) * u(0.6, 1.2) * u(0.9, 1.1, 1, 1, 3) + 128 + u(-30, 30)
    return (x + torch.randn_like(x) * u(0, 6)).clamp(0, 255)


def loss_of(lines, sums, true_lines, true_sums):
    """Border cross-entropy where there is a neighbour, plus the sums', a blank corner counting a tenth."""
    import torch
    import torch.nn.functional as F

    inside = torch.ones_like(true_lines)
    inside[:, [0, 2], :, -1] = inside[:, [1, 3], -1, :] = 0
    border = (F.binary_cross_entropy_with_logits(lines, true_lines, reduction="none") * inside).sum() / inside.sum()
    weight = torch.ones(MAX_SUM + 1, device=sums.device)
    weight[0] = 0.1
    return border + F.cross_entropy(sums, true_sums, weight=weight)


def wrong(lines, sums, true_lines, true_sums):
    """Per grid: wrong cage borders, wrong region borders, wrong sums."""
    import torch

    off = (lines > 0) != (true_lines > 0.5)
    off[:, [0, 2], :, -1] = off[:, [1, 3], -1, :] = False
    return torch.stack([off[:, :2].sum((1, 2, 3)), off[:, 2:].sum((1, 2, 3)), (sums.argmax(1) != true_sums).sum((1, 2))], 1)


def main() -> int:
    import mlflow
    import torch

    parser = argparse.ArgumentParser(description="Train the Cage CNN")
    parser.add_argument("--synth", type=Path, required=True, help="Output of scripts/synth_cage_cnn_data.py")
    parser.add_argument("--arch", default="cage_16-32-64-96-96", help="See cage_cnn_arch.py")
    parser.add_argument("--corners", type=Path, default=DEFAULT_CORNERS)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS, help="Groups the val split by puzzle")
    parser.add_argument("--source", nargs="*", default=[], choices=TRAIN_SOURCES,
                        help="Files of data/sources/ to train on too: classic grids, whatever is written in them")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--state", type=Path, help="Kept after each epoch; if it exists, training goes on from it")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="Train with uncommitted changes; the diff is logged as git_diff.patch")
    args = parser.parse_args()

    git_tags, git_diff = git_state(args.allow_dirty)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    amp = device.type == "cuda"

    samples = [s for s in load_dataset(args.corners) if s.size == 9]
    real_train, real_val = split_dataset(samples, args.labels, args.val_ratio, args.seed)
    source_train, source_val = split_dataset(load_sources(args.source), args.labels, args.val_ratio, args.seed)
    synth = load_synthetic(args.synth)
    train_items = [s for i, s in enumerate(synth) if i % SYNTH_VAL_EVERY] + load_real(real_train, REAL_DRAWS, rng)
    train_items += load_real(source_train, SOURCE_DRAWS, rng)
    train_loader = loader(train_items, args.batch_size, True, args.workers)
    val_loaders = {"synth": loader(synth[::SYNTH_VAL_EVERY], 64, False, 0), "real": loader(load_real(real_val + source_val, 0, rng), 64, False, 0)}

    torch.backends.cudnn.benchmark = True
    model = create_cage_model(args.arch).to(device)
    if device.type == "cuda":  # faster there; MPS cannot train with it
        model = model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=args.epochs * len(train_loader), pct_start=0.1)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    progress = Progress(args.state, args.seed, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler)

    use_repo_mlruns("sudoku-cage-cnn")
    with mlflow.start_run(run_id=progress.run_id) as run:
        mlflow.log_params({
            **{k: v for k, v in vars(args).items() if k not in ("synth", "corners", "labels", "allow_dirty", "state")},
            "num_synth": len(synth), "num_real_train": len(real_train), "num_real_val": len(real_val),
            "num_source_train": len(source_train), "num_source_val": len(source_val),
            "num_params": sum(p.numel() for p in model.parameters()), "device": device.type, "amp": amp,
        })
        mlflow.set_tags({**git_tags, "corners_sha256": file_sha256(args.corners),
                         "images_sha256": file_sha256_many(s.path for s in samples),
                         "synth_labels_sha256": file_sha256(args.synth / "labels.json"),
                         **{f"{source}_sha256": file_sha256(SOURCES / f"{source}.json") for source in args.source}})
        if git_diff:
            mlflow.log_text(git_diff, "git_diff.patch")

        best, stale = progress.kept.get("best", {"score": -1.0}), progress.kept.get("stale", 0)
        if not progress.epoch:
            progress.save(0, run.info.run_id)
        for epoch in range(progress.epoch + 1, args.epochs + 1):
            start, losses = time.time(), []
            model.train()
            for images, lines, sums in train_loader:
                # MPS would start computing before a non-blocking copy has arrived.
                images, lines, sums = (t.to(device, non_blocking=device.type == "cuda") for t in (images, lines, sums))
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    out = model(augment(images))
                loss = loss_of(*(t.float() for t in out), lines, sums)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                losses.append(loss.detach())
            model.eval()
            metrics = {"train_loss_epoch": float(torch.stack(losses).mean())}
            with torch.no_grad():
                for name, data in val_loaders.items():
                    off = torch.cat([wrong(*model(i.to(device)), l.to(device), s.to(device)) for i, l, s in data]).cpu().numpy()
                    metrics |= {f"{name}_{what}_exact": float((off[:, k] == 0).mean()) for k, what in enumerate(("cages", "regions", "sums"))}
                    metrics[f"{name}_exact"] = float((off == 0).all(1).mean())
            metrics["score"] = (metrics["synth_exact"] + metrics["real_exact"]) / 2
            metrics["epoch_duration_sec"] = time.time() - start
            mlflow.log_metrics(metrics, step=epoch)
            print(f"epoch={epoch:03d} loss={metrics['train_loss_epoch']:.4f} score={metrics['score']:.4f} "
                  + " ".join(f"{k}={v:.3f}" for k, v in metrics.items() if k.endswith("exact"))
                  + f" ({metrics['epoch_duration_sec']:.0f}s)", flush=True)
            stale += 1
            if metrics["score"] >= best["score"]:  # ties go to the later epoch
                best, stale = {"score": metrics["score"], "epoch": epoch, "arch": args.arch, "version": args.version,
                               "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}, 0
            progress.save(epoch, run.info.run_id, best=best, stale=stale)
            if stale >= args.patience:
                break
        mlflow.log_metrics({"best_score": best["score"], "best_epoch": best["epoch"]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"sudoku_cage_cnn_v{args.version}.pt"
            torch.save(best, path)
            mlflow.log_artifact(str(path))
        print(f"Run ID: {run.info.run_id}\nBest score: {best['score']:.4f} at epoch {best['epoch']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
