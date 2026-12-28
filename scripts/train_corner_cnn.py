"""Train the Corner CNN: a sudoku grid's corners, which way up it is, and its size (0: no grid).

Trains on the reviewed corners in data/labels/sudoku_corners.csv and the source
images under data/raw/images/ (including the gitignored local/). Corner labels
start at the grid's top left as it is read, so they give its turns too; what
lies beside the grid in the same images shows what is no grid.

Usage:
    uv run --extra ml python scripts/train_corner_cnn.py [--version X.Y.Z]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
import sys
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.cv.corner_cnn_arch import SIZES
from backend.cv.corner_cnn import crop_around, image_order
from scripts._paths import DATA_IMAGE_DIR, DEFAULT_CORNERS, load_corner_labels
from scripts._provenance import file_sha256, file_sha256_many, git_state
from scripts._tracking import use_repo_mlruns

DEFAULT_LABELS = REPO_ROOT / "data" / "labels" / "sudoku_labels.json"
LABELS_16X16 = REPO_ROOT / "data" / "labels" / "sudoku16_labels.json"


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
FLIP_RATIO, TURN_RATIO, COVER_RATIO = 0.25, 0.5, 0.15  # of augmented images
MIN_BESIDE = 0.12  # smallest part of an image that shows what lies beside its grid
MORE_GRIDS = {"paper-booklet-easy-1-angle.webp", "upload-317be342.jpg", "upload-5da866f1.jpg"}  # beside their grid lies another
SYNTH_VAL_EVERY = 30  # synthetic images held out for val: the real ones have hardly any 16x16
VIEW_WEIGHT = 0.5  # of the turns and size losses, next to the corners
PLACES_WEIGHT = 2.0  # of where positions are, next to whether they are inside


@dataclass(frozen=True)
class Sample:
    path: Path
    corners: np.ndarray  # as read (TL, TR, BR, BL), normalized
    size: int = 9
    twin: bool = False  # a page with two whole grids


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


def cover_corner(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """A floating window over one of the grid's corners, up to 2.5 cells in: phones put them on the screen."""
    size = image.shape[0]
    cell = max(1.0, float(np.ptp(pts, axis=0).max()) / 9)
    k = random.randrange(4)
    inward = np.sign(pts.mean(axis=0) - pts[k])
    near = pts[k] + inward * [random.uniform(0.3, 2.5) * cell, random.uniform(0.3, 2.5) * cell]
    far = near - inward * [random.uniform(2, 6) * cell, random.uniform(2, 6) * cell]
    x0, y0 = np.clip(np.minimum(near, far), 0, size).astype(int)
    x1, y1 = np.clip(np.maximum(near, far), 0, size).astype(int)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return image
    if random.random() < 0.5:  # a picture: a piece of this image, its colours changed
        sx, sy = random.randrange(size * 3 // 4), random.randrange(size * 3 // 4)
        window = cv2.resize(image[sy:sy + size // 4, sx:sx + size // 4], (x1 - x0, y1 - y0))
        window = np.clip(window * np.random.uniform(0.2, 1.1, 3), 0, 255)
    else:
        window = np.random.uniform(0, 255, 3) + np.linspace(-1, 1, y1 - y0)[:, None, None] * np.random.uniform(-60, 60, 3)
        window = np.clip(np.broadcast_to(window, (y1 - y0, x1 - x0, 3)), 0, 255)
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    radius = min(int(random.uniform(0, 0.8) * cell), (x1 - x0) // 2, (y1 - y0) // 2)
    cv2.rectangle(mask, (radius, 0), (x1 - x0 - 1 - radius, y1 - y0 - 1), 1, -1)
    cv2.rectangle(mask, (0, radius), (x1 - x0 - 1, y1 - y0 - 1 - radius), 1, -1)
    for cx in (radius, x1 - x0 - 1 - radius):
        for cy in (radius, y1 - y0 - 1 - radius):
            cv2.circle(mask, (cx, cy), radius, 1, -1)
    image = image.copy()
    image[y0:y1, x0:x1][mask > 0] = window.astype(np.uint8)[mask > 0]
    return image


def quarter_turns(image: np.ndarray, pts: np.ndarray, turns: int) -> tuple[np.ndarray, np.ndarray]:
    """A square image and its pixel points, turned clockwise."""
    side = image.shape[0] - 1
    for _ in range(turns % 4):
        pts = np.stack([side - pts[:, 1], pts[:, 0]], axis=1)
    return np.ascontiguousarray(np.rot90(image, -turns)), pts


def _apply_augmentation(
    image: np.ndarray, corners: np.ndarray, twin: bool = False, grid: bool = True,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Apply geometric + photometric augmentation to image and corners.

    Args:
        image: (size, size, 3) uint8 letterboxed image
        corners: (4, 2) normalized [0,1] in letterbox space, as read
        twin: two grids; the label is the first in reading order, so the page is not mirrored or turned
        grid: there is a grid at `corners`

    Returns:
        (augmented_image, augmented_corners, mirrored)
    """
    h, w = image.shape[:2]
    pts = corners.copy() * np.array([w, h], dtype=np.float32)

    if grid and random.random() < COVER_RATIO:
        image = cover_corner(image, pts)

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

    # Horizontal flip. Mirrored digits say nothing about which way up the grid is.
    mirrored = not twin and random.random() < FLIP_RATIO
    if mirrored:
        image = cv2.flip(image, 1)
        pts[:, 0] = w - 1 - pts[:, 0]
        # Swap TL<->TR, BL<->BR
        pts = pts[[1, 0, 3, 2]]
    if not twin and random.random() < TURN_RATIO:
        image, pts = quarter_turns(image, pts, random.randint(1, 3))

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

    return image, corners_out.astype(np.float32), mirrored


def load_dataset(corners_path: Path, images_dir: Path = DATA_IMAGE_DIR) -> list[Sample]:
    """The labeled images; every one must exist."""
    paths = {p.name: p for p in images_dir.rglob("*") if p.is_file()}
    sixteen = {Path(name).name for name in json.loads(LABELS_16X16.read_text())}
    samples = []
    for name, corners in load_corner_labels(corners_path).items():
        if name not in paths:
            raise FileNotFoundError(f"Image for corner label not found under {images_dir}: {name}")
        samples.append(Sample(paths[name], corners, 16 if name in sixteen else 9))
    return samples


def split_dataset(samples, labels_path: Path, val_ratio: float, seed: int):
    """Split by puzzle, so copies of one grid (rescaled, re-photographed) stay together.

    Each puzzle's side follows from a hash of its grid and the seed, so adding
    images never moves existing ones between train and val: a model trained on
    more data is compared with the previous one on the same val images.
    """
    grids = {Path(name).name: json.dumps(grid) for name, grid in json.loads(labels_path.read_text()).items()}
    groups = {grids.get(s.path.name, s.path.name) for s in samples}

    def draw(group: str) -> float:
        return int(hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()[:8], 16) / 2**32

    val_groups = {g for g in groups if draw(g) < val_ratio}
    train = [s for s in samples if grids.get(s.path.name, s.path.name) not in val_groups]
    val = [s for s in samples if grids.get(s.path.name, s.path.name) in val_groups]
    return train, val


def load_synthetic(synth_dir: Path) -> list[Sample]:
    """scripts/synth_corner_data.py output."""
    with (synth_dir / "labels.csv").open(newline="") as stream:
        views = {row["image"]: (int(row["size"]), row["twin"] == "1") for row in csv.DictReader(stream)}
    return [Sample(synth_dir / "images" / name, corners, *views[name])
            for name, corners in load_corner_labels(synth_dir / "labels.csv").items()]


def beside_grid(image: np.ndarray, corners: np.ndarray, rng: random.Random) -> np.ndarray | None:
    """A strip of the image above, below, left or right of the grid: keypads, text, no grid. None if all are small."""
    h, w = image.shape[:2]
    pts = corners * [w, h]
    x0, y0 = np.clip(np.floor(pts.min(axis=0)), 0, [w, h]).astype(int)
    x1, y1 = np.clip(np.ceil(pts.max(axis=0)), 0, [w, h]).astype(int)
    strips = [s for s in (image[:y0], image[y1:], image[:, :x0], image[:, x1:])
              if s.shape[0] * s.shape[1] >= MIN_BESIDE * h * w]
    return rng.choice(strips) if strips else None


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
    """PyTorch Dataset for the Corner CNN; images are letterboxed once and cached.

    `close(i)` says which samples are cached as close_view(), drawn from `rng`.
    With `beside`, samples are what lies beside their grids instead: no grid.
    `turns` turns every image clockwise (val; training turns them at random).

    Items are (image, corners as the image shows them, turns, index of the
    size in SIZES); turns is -1 where the image does not tell.
    """

    def __init__(self, samples: list[Sample], augment: bool, size: int = INPUT_SIZE, close=lambda i: False,
                 rng: random.Random | None = None, beside: bool = False, turns: int = 0):
        torch, _, Dataset = _import_torch()
        cache = []
        for i, sample in enumerate(samples):
            image, corners, grid_size = cv2.imread(str(sample.path)), sample.corners, sample.size
            if image is None:
                raise FileNotFoundError(f"Cannot read: {sample.path}")
            if beside and sample.path.name in MORE_GRIDS:
                continue
            if beside:
                image, grid_size = beside_grid(image, corners, rng), 0
                if image is None:
                    continue
            elif close(i) and grid_size:
                image, corners = close_view(image, corners, rng)
            h, w = image.shape[:2]
            padded, scale, pad_x, pad_y = _letterbox(image, size)
            corners = _corners_to_letterbox(corners, w, h, scale, pad_x, pad_y, size)
            if turns:
                padded, corners = quarter_turns(padded, corners * size, turns)
                corners = (corners / size).astype(np.float32)
            cache.append((padded, corners, grid_size, sample.twin))

        class _Impl(Dataset):
            def __len__(self):
                return len(cache)

            def __getitem__(self, idx):
                padded, lb_corners, grid_size, twin = cache[idx]
                mirrored = False
                if augment:
                    padded, lb_corners, mirrored = _apply_augmentation(padded, lb_corners, twin, grid=grid_size > 0)
                lb_corners, turned = image_order(lb_corners)
                # HWC BGR → CHW RGB; to_input() scales it on the device, where that is cheap.
                return (torch.from_numpy(padded[:, :, ::-1].transpose(2, 0, 1).copy()),
                        torch.from_numpy(lb_corners.flatten()),
                        turned if grid_size and not mirrored else -1, SIZES.index(grid_size))

        self.impl = _Impl()


def memory_format(device):
    """Channels last on CUDA, where that and `amp` halve a step's time on a T4; MPS cannot train with it."""
    torch, _, _ = _import_torch()
    return torch.channels_last if torch.device(device).type == "cuda" else torch.preserve_format


def to_input(images, device):
    """uint8 batch -> float32 in [0, 1] on the device."""
    return images.to(device, memory_format=memory_format(device)).float() / 255.0


def model_loss(model, images, corners, turns, sizes, sigma: float, amp: bool = False):
    """(loss, predicted corners, turns, size indices). Images without a grid have no corners to learn.

    `amp` runs the model in 16 bits on a GPU; the losses, with their tiny probabilities, stay in 32.
    """
    torch, _, _ = _import_torch()

    with torch.autocast(images.device.type, dtype=torch.float16, enabled=amp):
        *outputs, places = model.logits(images)
    heatmaps, turn_logits, size_logits = (output.float() for output in outputs)
    per_image, predicted = heatmap_loss(heatmaps, corners, sigma)
    has_grid = (sizes != 0).to(per_image.dtype)
    told = (turns >= 0).to(per_image.dtype)
    entropy = torch.nn.functional.cross_entropy
    turn_loss = (entropy(turn_logits, turns.clamp_min(0), reduction="none") * told).sum() / told.sum().clamp_min(1)
    loss = (per_image * has_grid).sum() / has_grid.sum().clamp_min(1)
    loss = loss + VIEW_WEIGHT * (turn_loss + entropy(size_logits, sizes))
    if places is not None:
        loss = loss + places_loss(places, corners, turns, sizes)
    return loss, predicted, turn_logits.argmax(1), size_logits.argmax(1)


def places_loss(places, corners, turns, sizes):
    """How wrong the positions are about being in the grid, and those in it about where.

    places: (N, 3, H, W), logit of being inside, place along the reader's rows and columns.
    Where the image does not tell its turns (mirrored) only the first counts.
    """
    torch, _, _ = _import_torch()
    n, _, h, w = places.shape
    ys, xs = torch.meshgrid((torch.arange(h, device=places.device) + 0.5) / h,
                            (torch.arange(w, device=places.device) + 0.5) / w, indexing="ij")
    order = (torch.arange(4, device=turns.device)[None] + turns.clamp_min(0)[:, None]) % 4
    quads = corners.view(n, 4, 2).gather(1, order[..., None].expand(-1, -1, 2))
    u, v = places_in(quads, xs, ys)
    inside = ((u > 0) & (u < 1) & (v > 0) & (v < 1) & (sizes != 0)[:, None, None]).to(places.dtype)
    told = inside * (turns >= 0)[:, None, None]
    off = (places[:, 1] - u).abs() + (places[:, 2] - v).abs()
    seen = torch.nn.functional.binary_cross_entropy_with_logits(places[:, 0], inside)
    return seen + PLACES_WEIGHT * (off * told).sum() / told.sum().clamp_min(1)


def places_in(quads, xs, ys):
    """Where image points are in the unit square whose corners `quads` (N, 4, 2; TL, TR, BR, BL) show."""
    torch, _, _ = _import_torch()
    x, y = quads.unbind(-1)
    sx, sy = x[:, 0] - x[:, 1] + x[:, 2] - x[:, 3], y[:, 0] - y[:, 1] + y[:, 2] - y[:, 3]
    x1, x2, y1, y2 = x[:, 1] - x[:, 2], x[:, 3] - x[:, 2], y[:, 1] - y[:, 2], y[:, 3] - y[:, 2]
    det = x1 * y2 - x2 * y1
    det = torch.where(det.abs() < 1e-6, torch.full_like(det, 1e-6), det)
    g, k = (sx * y2 - x2 * sy) / det, (x1 * sy - sx * y1) / det
    one = torch.ones_like(g)
    # The square to the quad, by columns; its inverse up to scale is their cross products.
    a = torch.stack([x[:, 1] - x[:, 0] + g * x[:, 1], y[:, 1] - y[:, 0] + g * y[:, 1], g], 1)
    b = torch.stack([x[:, 3] - x[:, 0] + k * x[:, 3], y[:, 3] - y[:, 0] + k * y[:, 3], k], 1)
    c = torch.stack([x[:, 0], y[:, 0], one], 1)
    rows = [torch.linalg.cross(b, c), torch.linalg.cross(c, a), torch.linalg.cross(a, b)]
    u, v, scale = (r[:, 0, None, None] * xs + r[:, 1, None, None] * ys + r[:, 2, None, None] for r in rows)
    scale = torch.where(scale.abs() < 1e-6, torch.full_like(scale, 1e-6), scale)
    return u / scale, v / scale


def heatmap_loss(heatmaps, targets, sigma: float):
    """Per image, coordinate L1 in heatmap pixels plus KL from a Gaussian at each corner (DSNT-style).

    The L1 is on the mean of the whole heatmap, which pulls stray peaks in; the
    corners returned are the ones the exported model gives.
    """
    torch, _, _ = _import_torch()
    from backend.cv.corner_cnn_arch import peak_argmax, soft_argmax

    coords, prob = soft_argmax(heatmaps)
    n, k, h, w = prob.shape
    target = targets.view(n, k, 2)
    scale = torch.tensor([w, h], dtype=coords.dtype, device=coords.device)
    coord_loss = (torch.abs(coords - target) * scale).sum(-1).mean(-1)
    xs = torch.arange(w, dtype=prob.dtype, device=prob.device) + 0.5
    ys = torch.arange(h, dtype=prob.dtype, device=prob.device) + 0.5
    tx, ty = (target[..., 0] * w)[..., None, None], (target[..., 1] * h)[..., None, None]
    gauss = torch.exp(-((xs[None, None, None, :] - tx) ** 2 + (ys[None, None, :, None] - ty) ** 2) / (2 * sigma ** 2))
    gauss = gauss / gauss.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
    kl = (gauss * (torch.log(gauss.clamp_min(1e-12)) - torch.log(prob.clamp_min(1e-12)))).sum(dim=(-2, -1)).mean(-1)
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
    parser.add_argument("--arch", default="heatmap", help="heatmap or tiny_<w4>-<w8>-<w16>-<w32> (corner_cnn_arch)")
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
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                        help="Mixed precision, on CUDA only")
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
    synth_val, synth_samples = synth_samples[::SYNTH_VAL_EVERY], [
        s for i, s in enumerate(synth_samples) if i % SYNTH_VAL_EVERY]
    size = args.input_size
    # Every real image is seen whole and close up, real_repeat times each; every other synthetic one is close up.
    rng = random.Random(args.seed)
    whole = CornerDataset(train_samples, augment=True, size=size).impl
    close = [CornerDataset(train_samples, augment=True, size=size, close=lambda i: True, rng=rng).impl
             for _ in range(min(CLOSE_DRAWS, args.real_repeat))]
    beside = [CornerDataset(train_samples, augment=True, size=size, rng=rng, beside=True).impl for _ in range(3)]
    train_sets = [d for k in range(args.real_repeat) for d in (whole, close[k % len(close)])] + beside
    if synth_samples:
        train_sets.append(CornerDataset(synth_samples, augment=True, size=size, close=lambda i: i % 2, rng=rng).impl)
    # Augmentation keeps a Colab GPU waiting. Workers are forked there; on macOS each would copy the cache.
    workers = {"num_workers": 2, "persistent_workers": True} if device.type == "cuda" else {}
    train_loader = DataLoader(ConcatDataset(train_sets), batch_size=args.batch_size, shuffle=True, **workers)
    val_sets = {"whole": {}, "close": {"close": lambda i: True}, "beside": {"beside": True}}
    for name in ("whole", "close"):
        val_sets |= {f"{name}_{turns}": {**val_sets[name], "turns": turns} for turns in (1, 2, 3)}
    val_sets = {name: CornerDataset(val_samples, augment=False, size=size, rng=random.Random(args.seed), **options).impl
                for name, options in val_sets.items()}
    if synth_val:
        val_sets["synth"] = CornerDataset(synth_val, augment=False, size=size, close=lambda i: i % 2, rng=rng).impl
    val_loaders = {name: DataLoader(data, batch_size=args.batch_size) for name, data in val_sets.items()}

    from backend.cv.corner_cnn_arch import create_corner_model
    model = create_corner_model(args.arch, pretrained=args.pretrained)
    model = model.to(device, memory_format=memory_format(device))
    head = [p for name, p in model.named_parameters() if not name.startswith("backbone.")]

    # Phase 1: freeze backbone
    for param in model.backbone.parameters():
        param.requires_grad = args.freeze_epochs == 0
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.backbone_lr},
        {"params": head, "lr": args.head_lr},
    ], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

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
            "num_synth_val": len(synth_val),
            "real_repeat": args.real_repeat,
            "input_size": size,
            "pretrained": args.pretrained and not args.arch.startswith("tiny_"),
            "num_params": sum(p.numel() for p in model.parameters()),
            "device": device.type,
            "amp": amp,
        })
        tags = {
            **git_tags,
            "corners_sha256": file_sha256(args.corners),
            "images_sha256": file_sha256_many(s.path for s in samples),
        }
        if args.synth:
            tags["synth_labels_sha256"] = file_sha256(args.synth / "labels.csv")
        mlflow.set_tags(tags)
        if git_diff:
            mlflow.log_text(git_diff, "git_diff.patch")
        mlflow.log_dict({
            "train": sorted(s.path.name for s in train_samples),
            "val": sorted(s.path.name for s in val_samples),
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
            for images, *targets in train_loader:
                optimizer.zero_grad(set_to_none=True)
                loss, *_ = model_loss(
                    model, to_input(images, device), *(t.to(device) for t in targets), args.heatmap_sigma, amp)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                train_loss += loss.item()
            train_loss /= max(1, len(train_loader))
            scheduler.step()

            model.eval()
            results, losses = {}, []  # per val set: corners, turns and size indices, each (predicted, true)
            with torch.no_grad():
                for name, loader in val_loaders.items():
                    batches = []
                    for images, *targets in loader:
                        targets = [t.to(device) for t in targets]
                        loss, *predicted = model_loss(model, to_input(images, device), *targets, args.heatmap_sigma)
                        if name in ("whole", "close"):
                            losses.append(loss.item())
                        batches.append([t.cpu().numpy() for t in (*predicted, *targets)])
                    corners_p, turns_p, sizes_p, corners_t, turns_t, sizes_t = map(np.concatenate, zip(*batches))
                    results[name] = (corners_p, corners_t), (turns_p, turns_t), (sizes_p, sizes_t)
            val_loss = float(np.mean(losses))
            metrics = compute_metrics(*results["whole"][0], size)
            metrics["close_warp_iou"] = compute_metrics(*results["close"][0], size)["warp_iou"]
            real = [r for name, r in results.items() if name.startswith(("whole", "close"))]
            metrics["turns_acc"] = float(np.mean([np.mean(p == t) for _, (p, t), _ in real]))
            for name in ("whole", "close", "beside", "synth"):
                if name in results:
                    p, t = results[name][2]
                    metrics[f"size_acc_{name}"] = float(np.mean(p == t))
            sizes_acc = [v for k, v in metrics.items() if k.startswith("size_acc_")]
            score = float(np.mean([metrics["warp_iou"], metrics["close_warp_iou"], metrics["turns_acc"], np.mean(sizes_acc)]))
            epoch_duration = time.time() - epoch_start

            print(
                f"epoch={epoch:03d} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"corner_mae={metrics['corner_mae']:.4f} warp_iou={metrics['warp_iou']:.4f} "
                f"close_warp_iou={metrics['close_warp_iou']:.4f} turns={metrics['turns_acc']:.4f} "
                f"sizes={'/'.join(f'{v:.3f}' for v in sizes_acc)} "
                f"({epoch_duration:.0f}s)", flush=True,
            )
            mlflow.log_metrics({
                "train_loss_epoch": train_loss,
                "val_loss": val_loss,
                **metrics,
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
