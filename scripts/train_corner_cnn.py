"""Train corner regression CNN for sudoku grid detection.

Trains on the reviewed corners in data/labels/sudoku_corners.csv and the source
images under data/raw/images/ (including the gitignored local/).

Usage:
    uv run --extra ml python scripts/train_corner_cnn.py [--version X.Y.Z]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
import sys
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.cv.corner_cnn_detector import crop_around
from scripts._paths import DATA_IMAGE_DIR, DEFAULT_CORNERS, load_corner_labels
from scripts._provenance import file_sha256, file_sha256_many, git_state
from scripts._tracking import use_repo_mlruns

DEFAULT_LABELS = REPO_ROOT / "data" / "labels" / "sudoku_labels.json"


def _import_torch():
    try:
        import torch
        from torch.utils.data import DataLoader, Dataset
        return torch, DataLoader, Dataset
    except ImportError as exc:
        raise RuntimeError("PyTorch required. Run: uv sync --extra ml") from exc


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

INPUT_SIZE = 256  # default; --input-size
CUT_RATIO, CUT_MAX = 0.4, 0.1  # close views cropped into the grid, and how far (a cell is 0.11)
ROUGH = 0.1  # error of the first quad's corners, as a part of the grid's extent
CLOSE_DRAWS = 5  # close views cached per real image


def _letterbox(image: np.ndarray, size: int = INPUT_SIZE) -> tuple[np.ndarray, float, float, float]:
    """Letterbox resize to size x size.

    Returns (padded_image, scale, pad_x, pad_y).
    """
    h, w = image.shape[:2]
    scale = size / max(h, w)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_x = (size - new_w) / 2.0
    pad_y = (size - new_h) / 2.0
    top = int(round(pad_y - 0.1))
    left = int(round(pad_x - 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, size - new_h - top,
        left, size - new_w - left,
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    return padded, scale, float(left), float(top)


def _corners_to_letterbox(
    corners: np.ndarray, w: int, h: int, scale: float, pad_x: float, pad_y: float, size: int = INPUT_SIZE,
) -> np.ndarray:
    """Convert normalized [0,1] corners to letterbox-normalized [0,1] coords."""
    lb = np.zeros_like(corners)
    lb[:, 0] = (corners[:, 0] * w * scale + pad_x) / size
    lb[:, 1] = (corners[:, 1] * h * scale + pad_y) / size
    return lb.astype(np.float32)


def _apply_augmentation(
    image: np.ndarray, corners: np.ndarray, flip: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Apply geometric + photometric augmentation to image and corners.

    Args:
        image: (size, size, 3) uint8 letterboxed image
        corners: (4, 2) normalized [0,1] in letterbox space
        flip: also mirror half of the images

    Returns:
        (augmented_image, augmented_corners)
    """
    h, w = image.shape[:2]
    pts = corners.copy() * np.array([w, h], dtype=np.float32)

    # Random perspective
    if random.random() < 0.5:
        max_d = 0.08 * max(w, h)
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = src + np.random.uniform(-max_d, max_d, src.shape).astype(np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        image = cv2.warpPerspective(image, M, (w, h), borderValue=(114, 114, 114))
        pts_h = np.hstack([pts, np.ones((4, 1), dtype=np.float32)])
        pts_t = (M @ pts_h.T).T
        pts = pts_t[:, :2] / pts_t[:, 2:3]

    # Random affine (rotation + scale + translate)
    if random.random() < 0.5:
        angle = random.uniform(-15, 15)
        scale = random.uniform(0.8, 1.2)
        tx = random.uniform(-0.1, 0.1) * w
        ty = random.uniform(-0.1, 0.1) * h
        center = (w / 2, h / 2)
        M = cv2.getRotationMatrix2D(center, angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        image = cv2.warpAffine(image, M, (w, h), borderValue=(114, 114, 114))
        pts_h = np.hstack([pts, np.ones((4, 1), dtype=np.float32)])
        pts = (M @ pts_h.T).T

    # Horizontal flip
    if flip and random.random() < 0.5:
        image = cv2.flip(image, 1)
        pts[:, 0] = w - pts[:, 0]
        # Swap TL<->TR, BL<->BR
        pts = pts[[1, 0, 3, 2]]

    # Clamp and re-normalize
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    corners_out = pts / np.array([w, h], dtype=np.float32)

    # Photometric augmentation (no label change)
    if random.random() < 0.3:
        alpha = random.uniform(0.7, 1.3)
        beta = random.uniform(-30, 30)
        image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

    if random.random() < 0.2:
        k = random.choice([3, 5])
        image = cv2.GaussianBlur(image, (k, k), 0)

    if random.random() < 0.1:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    return image, corners_out.astype(np.float32)


def load_dataset(corners_path: Path, images_dir: Path = DATA_IMAGE_DIR):
    """Return [(image_path, corners_4x2_normalized)]; every labeled image must exist."""
    paths = {p.name: p for p in images_dir.rglob("*") if p.is_file()}
    samples = []
    for name, corners in load_corner_labels(corners_path).items():
        if name not in paths:
            raise FileNotFoundError(f"Image for corner label not found under {images_dir}: {name}")
        samples.append((paths[name], corners))
    return samples


def split_dataset(samples, labels_path: Path, val_ratio: float, seed: int):
    """Split by puzzle, so copies of one grid (rescaled, re-photographed) stay together.

    Each puzzle's side follows from a hash of its grid and the seed, so adding
    images never moves existing ones between train and val: a model trained on
    more data is compared with the previous one on the same val images.
    """
    grids = {Path(name).name: json.dumps(grid) for name, grid in json.loads(labels_path.read_text()).items()}
    groups = {grids.get(path.name, path.name) for path, _ in samples}

    def draw(group: str) -> float:
        return int(hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()[:8], 16) / 2**32

    val_groups = {g for g in groups if draw(g) < val_ratio}
    train = [s for s in samples if grids.get(s[0].name, s[0].name) not in val_groups]
    val = [s for s in samples if grids.get(s[0].name, s[0].name) in val_groups]
    return train, val


def load_synthetic(synth_dir: Path):
    """[(image_path, corners)] from scripts/synth_corner_data.py output."""
    return [(synth_dir / "images" / name, corners)
            for name, corners in load_corner_labels(synth_dir / "labels.csv").items()]


def close_view(image: np.ndarray, corners: np.ndarray, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """What the detector's refine() sees around a rough first quad.

    Some images first lose up to CUT_MAX of the grid's extent at one or two
    edges, as a screenshot crops a board: those corners end up in the gray.
    """
    h, w = image.shape[:2]
    pts = (corners * [w, h]).astype(np.float32)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    if rng.random() < CUT_RATIO:
        for side in rng.sample(("left", "top", "right", "bottom"), rng.choice((1, 2))):
            axis = 0 if side in ("left", "right") else 1
            depth = rng.uniform(0, CUT_MAX) * (hi[axis] - lo[axis])
            size = image.shape[1 - axis]
            if side in ("left", "top"):
                cut = int(np.clip(lo[axis] + depth, 0, size - 1))
                image = image[:, cut:] if axis == 0 else image[cut:]
                pts[:, axis] -= cut
                lo[axis] -= cut
                hi[axis] -= cut
            else:
                cut = int(np.clip(hi[axis] - depth, 1, size))
                image = image[:, :cut] if axis == 0 else image[:cut]
    h, w = image.shape[:2]
    # The first quad is a little off, and never outside the image.
    rough = pts + np.float32([[rng.uniform(-ROUGH, ROUGH) for _ in range(2)] for _ in range(4)]) * (hi - lo)
    crop, offset = crop_around(image, np.clip(rough, 0, [w - 1, h - 1]).astype(np.float32))
    return crop, (pts - offset) / np.float32([crop.shape[1], crop.shape[0]])


class CornerDataset:
    """PyTorch Dataset for corner regression; images are letterboxed once and cached.

    `close(i)` says which samples are cached as close_view(), drawn from `rng`.
    Synthetic pages with two grids are labeled with the first in reading order,
    so they are not mirrored (`flip`).
    """

    def __init__(self, samples, augment: bool, size: int = INPUT_SIZE, close=lambda i: False,
                 rng: random.Random | None = None, flip: bool = True):
        torch, _, Dataset = _import_torch()
        cache = []
        for i, (img_path, corners) in enumerate(samples):
            image = cv2.imread(str(img_path))
            if image is None:
                raise FileNotFoundError(f"Cannot read: {img_path}")
            if close(i):
                image, corners = close_view(image, corners, rng)
            h, w = image.shape[:2]
            padded, scale, pad_x, pad_y = _letterbox(image, size)
            cache.append((padded, _corners_to_letterbox(corners, w, h, scale, pad_x, pad_y, size)))

        class _Impl(Dataset):
            def __len__(self):
                return len(cache)

            def __getitem__(self, idx):
                padded, lb_corners = cache[idx]
                if augment:
                    padded, lb_corners = _apply_augmentation(padded, lb_corners, flip)
                # HWC BGR → CHW RGB; to_input() scales it on the device, where that is cheap.
                return torch.from_numpy(padded[:, :, ::-1].transpose(2, 0, 1).copy()), torch.from_numpy(lb_corners.flatten())

        self.impl = _Impl()


def to_input(images, device):
    """uint8 batch -> float32 in [0, 1] on the device."""
    return images.to(device).float() / 255.0


def heatmap_loss(model, images, targets, sigma: float):
    """Coordinate L1 in heatmap pixels plus KL from a Gaussian at each corner (DSNT-style).

    The L1 is on the mean of the whole heatmap, which pulls stray peaks in; the
    corners returned are the ones the exported model gives.
    """
    torch, _, _ = _import_torch()
    from backend.cv.corner_cnn_arch import peak_argmax, soft_argmax

    coords, prob = soft_argmax(model.heatmaps(images))
    n, k, h, w = prob.shape
    target = targets.view(n, k, 2)
    scale = torch.tensor([w, h], dtype=coords.dtype, device=coords.device)
    coord_loss = (torch.abs(coords - target) * scale).sum(-1).mean()
    xs = torch.arange(w, dtype=prob.dtype, device=prob.device) + 0.5
    ys = torch.arange(h, dtype=prob.dtype, device=prob.device) + 0.5
    tx, ty = (target[..., 0] * w)[..., None, None], (target[..., 1] * h)[..., None, None]
    gauss = torch.exp(-((xs[None, None, None, :] - tx) ** 2 + (ys[None, None, :, None] - ty) ** 2) / (2 * sigma ** 2))
    gauss = gauss / gauss.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
    kl = (gauss * (torch.log(gauss.clamp_min(1e-12)) - torch.log(prob.clamp_min(1e-12)))).sum(dim=(-2, -1)).mean()
    return coord_loss + kl, peak_argmax(prob.detach()).flatten(1)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def compute_metrics(pred: np.ndarray, target: np.ndarray, size: int = INPUT_SIZE) -> dict:
    """Compute corner_mae and warp_iou.

    Args:
        pred: (N, 8) predicted normalized corners
        target: (N, 8) ground truth normalized corners
    """
    # Corner MAE
    corner_mae = float(np.abs(pred - target).mean())

    # Warp IoU: for each sample, compute IoU of the quadrilateral
    ious = []
    for i in range(pred.shape[0]):
        p_pts = (pred[i].reshape(4, 2) * size).astype(np.int32)
        t_pts = (target[i].reshape(4, 2) * size).astype(np.int32)

        p_mask = np.zeros((size, size), dtype=np.uint8)
        t_mask = np.zeros((size, size), dtype=np.uint8)
        cv2.fillConvexPoly(p_mask, p_pts, 1)
        cv2.fillConvexPoly(t_mask, t_pts, 1)

        intersection = float((p_mask & t_mask).sum())
        union = float((p_mask | t_mask).sum())
        ious.append(intersection / union if union > 0 else 0.0)

    return {
        "corner_mae": corner_mae,
        "warp_iou": float(np.mean(ious)),
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Train the Corner CNN")
    parser.add_argument("--arch", default="heatmap", help="regress, heatmap or tiny_<w4>-<w8>-<w16>-<w32> (corner_cnn_arch)")
    parser.add_argument("--input-size", type=int, default=INPUT_SIZE, help="Letterboxed input side, a multiple of 32")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True,
                        help="ImageNet weights for the MobileNetV3 archs (tiny_ always trains from scratch)")
    parser.add_argument("--corners", type=Path, default=DEFAULT_CORNERS)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS, help="Groups the val split by puzzle")
    parser.add_argument("--synth", type=Path, default=None,
                        help="Synthetic data from scripts/synth_corner_data.py, added to training only")
    parser.add_argument("--real-repeat", type=int, default=10, help="Real training images per epoch, as copies")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--freeze-epochs", type=int, default=0)
    parser.add_argument("--heatmap-sigma", type=float, default=1.0, help="Target Gaussian, in heatmap pixels")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--version", type=str, default="2.0.0")
    parser.add_argument(
        "--allow-dirty", action="store_true",
        help="Train with uncommitted changes; the diff is logged as git_diff.patch",
    )
    return parser.parse_args()


def main() -> int:
    import mlflow

    torch, DataLoader, _ = _import_torch()
    from torch.utils.data import ConcatDataset

    args = parse_args()
    git_tags, git_diff = git_state(args.allow_dirty)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )

    samples = load_dataset(args.corners)
    train_samples, val_samples = split_dataset(samples, args.labels, args.val_ratio, args.seed)
    synth_samples = load_synthetic(args.synth) if args.synth else []
    size = args.input_size
    # Every real image is seen whole and close up, real_repeat times each; every other synthetic one is close up.
    rng = random.Random(args.seed)
    whole = CornerDataset(train_samples, augment=True, size=size).impl
    close = [CornerDataset(train_samples, augment=True, size=size, close=lambda i: True, rng=rng).impl
             for _ in range(min(CLOSE_DRAWS, args.real_repeat))]
    train_sets = [d for k in range(args.real_repeat) for d in (whole, close[k % len(close)])]
    if synth_samples:
        train_sets.append(CornerDataset(synth_samples, augment=True, size=size, close=lambda i: i % 2, rng=rng,
                                        flip=False).impl)
    # Augmentation keeps a Colab GPU waiting. Workers are forked there; on macOS each would copy the cache.
    workers = {"num_workers": 2, "persistent_workers": True} if device.type == "cuda" else {}
    train_loader = DataLoader(ConcatDataset(train_sets), batch_size=args.batch_size, shuffle=True, **workers)
    val_loader = DataLoader(  # whole images first, then their close views
        ConcatDataset([
            CornerDataset(val_samples, augment=False, size=size).impl,
            CornerDataset(val_samples, augment=False, size=size, close=lambda i: True, rng=rng).impl,
        ]),
        batch_size=args.batch_size, shuffle=False, num_workers=0,
    )

    from backend.cv.corner_cnn_arch import create_corner_model
    model = create_corner_model(args.arch, pretrained=args.pretrained).to(device)
    head = [p for name, p in model.named_parameters() if not name.startswith("backbone.")]

    if args.arch != "regress":  # heatmap and tiny_ archs
        def step(images, targets):
            return heatmap_loss(model, images, targets, args.heatmap_sigma)
    else:
        smooth_l1 = torch.nn.SmoothL1Loss()

        def step(images, targets):
            preds = model(images)
            return smooth_l1(preds, targets), preds

    # Phase 1: freeze backbone
    for param in model.backbone.parameters():
        param.requires_grad = args.freeze_epochs == 0
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.backbone_lr},
        {"params": head, "lr": args.head_lr},
    ], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    use_repo_mlruns("sudoku-corner-cnn")
    with mlflow.start_run() as run:
        mlflow.log_params({
            "arch": args.arch,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "head_lr": args.head_lr,
            "backbone_lr": args.backbone_lr,
            "weight_decay": args.weight_decay,
            "freeze_epochs": args.freeze_epochs,
            "heatmap_sigma": args.heatmap_sigma,
            "val_ratio": args.val_ratio,
            "seed": args.seed,
            "patience": args.patience,
            "version": args.version,
            "num_train": len(train_samples),
            "num_val": len(val_samples),
            "num_synth": len(synth_samples),
            "real_repeat": args.real_repeat,
            "input_size": size,
            "pretrained": args.pretrained and not args.arch.startswith("tiny_"),
            "num_params": sum(p.numel() for p in model.parameters()),
            "device": device.type,
        })
        tags = {
            **git_tags,
            "corners_sha256": file_sha256(args.corners),
            "images_sha256": file_sha256_many(path for path, _ in samples),
        }
        if args.synth:
            tags["synth_labels_sha256"] = file_sha256(args.synth / "labels.csv")
        mlflow.set_tags(tags)
        if git_diff:
            mlflow.log_text(git_diff, "git_diff.patch")
        mlflow.log_dict({
            "train": sorted(path.name for path, _ in train_samples),
            "val": sorted(path.name for path, _ in val_samples),
        }, "split.json")

        best_score = -1.0
        best_state = None
        epochs_no_improve = 0

        for epoch in range(1, args.epochs + 1):
            epoch_start = time.time()
            if epoch == args.freeze_epochs + 1 and args.freeze_epochs:
                for param in model.backbone.parameters():
                    param.requires_grad = True
                print(f"=== Epoch {epoch}: unfreezing backbone ===")

            model.train()
            train_loss = 0.0
            for images, targets in train_loader:
                images, targets = to_input(images, device), targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss, _ = step(images, targets)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            train_loss /= max(1, len(train_loader))
            scheduler.step()

            model.eval()
            all_preds, all_targets = [], []
            val_loss = 0.0
            with torch.no_grad():
                for images, targets in val_loader:
                    images, targets = to_input(images, device), targets.to(device)
                    loss, preds = step(images, targets)
                    val_loss += loss.item()
                    all_preds.append(preds.cpu().numpy())
                    all_targets.append(targets.cpu().numpy())
            val_loss /= max(1, len(val_loader))
            preds, targets, n = np.concatenate(all_preds), np.concatenate(all_targets), len(val_samples)
            metrics = compute_metrics(preds[:n], targets[:n], size)
            metrics["close_warp_iou"] = compute_metrics(preds[n:], targets[n:], size)["warp_iou"]
            score = (metrics["warp_iou"] + metrics["close_warp_iou"]) / 2
            epoch_duration = time.time() - epoch_start

            print(
                f"epoch={epoch:03d} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"corner_mae={metrics['corner_mae']:.4f} warp_iou={metrics['warp_iou']:.4f} "
                f"close_warp_iou={metrics['close_warp_iou']:.4f} "
                f"({epoch_duration:.0f}s)", flush=True,
            )
            mlflow.log_metrics({
                "train_loss_epoch": train_loss,
                "val_loss": val_loss,
                "corner_mae": metrics["corner_mae"],
                "warp_iou": metrics["warp_iou"],
                "close_warp_iou": metrics["close_warp_iou"],
                "score": score,
                "lr": optimizer.param_groups[0]["lr"],
                "epoch_duration_sec": epoch_duration,
            }, step=epoch)

            # Ties go to the later epoch: the val set is small and saturates.
            if score >= best_score:
                best_score = score
                best_state = {
                    "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "arch": args.arch,
                    "version": args.version,
                    "input_size": size,
                    "best_score": best_score,
                    "epoch": epoch,
                }
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"Early stop at epoch={epoch}")
                break

        if best_state is None:
            raise RuntimeError("No valid checkpoint produced")
        mlflow.log_metrics({"best_score": best_score, "best_epoch": best_state["epoch"]})

        with tempfile.TemporaryDirectory() as tmpdir:
            pt_path = Path(tmpdir) / f"sudoku_corner_cnn_v{args.version}.pt"
            torch.save(best_state, pt_path)
            mlflow.log_artifact(str(pt_path))

        print(f"Run ID: {run.info.run_id}")
        print(f"Best score: {best_score:.4f} at epoch {best_state['epoch']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
