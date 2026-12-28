"""Corner CNN architectures for sudoku grid detection.

All take a letterboxed RGB image and give (`CornerCNN.forward`):

- ``corners`` (N, 8), in [0, 1] relative to the input: the grid's corners as
  the image shows them, (x_tl, y_tl, x_tr, y_tr, x_br, y_br, x_bl, y_bl).
- ``turns`` (N, 4): probabilities that the first of them is, for an upright
  reader, the grid's top left, top right, bottom right or bottom left corner.
  See `reading_order`.
- ``size`` (N, len(SIZES)): probabilities of the grid's size, 0 for no grid.

Archs:

- ``heatmap`` (training versions 2.x): MobileNetV3-Small with a small FPN to
  stride 4, one heatmap per corner, and a soft-argmax around each heatmap's
  peak that turns it into sub-pixel coordinates.
- ``tiny_<w4>-<w8>-<w16>-<w32>`` (3.x): the heatmap head on a small
  depthwise-separable backbone trained from scratch, with the given widths at
  strides 4 to 32 (two convs each, after a stride-2 stem to 16 channels).
  Stride 32 lets every corner see the whole grid: locally an outer corner
  looks like a box corner inside it. A ``_ctx`` suffix adds context at
  stride 32 (dilated separable convs and a global-pool branch): without it
  the tiny nets placed corners on a keypad next to the grid.

``size`` (5.x) comes from the stride-32 features, pooled over the image. So did
``turns`` in 5.0, which turned even images it had trained on the wrong way:
pooled that far, a thin digit's shape is gone. Since 5.1 every position at
stride 8, which sees about one digit, votes on the turns with a weight of its
own.

A ``_cells`` suffix asks every position at stride 8 where it is instead: in the
grid or not, and how far along the reader's rows and columns. The turns follow
from these places, and every position has an answer to learn, not one per image.
The size comes from votes.
"""

from __future__ import annotations

ARCHS = ("heatmap", "tiny_16-32-64-128", "tiny_16-32-64-128_ctx", "tiny_16-32-64-128_ctx_cells")
SIZES = (0, 6, 9, 16)  # classes of the ``size`` output; 0 is no grid
FPN_CHANNELS = 64
TINY_FPN_CHANNELS = 32
PEAK_RADIUS = 4  # in heatmap pixels: four sigmas of the training target
PLACES_SHARPNESS = 2.0  # a quarter turn off, the corners' squared distances sum to 4: a logit of -8


def _import():
    try:
        import timm
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as exc:
        raise RuntimeError("timm and PyTorch required. Run: uv sync --extra ml") from exc
    return timm, torch, nn, F


def soft_argmax(logits):
    """(N, K, H, W) logits -> ((N, K, 2) coordinates in [0, 1], (N, K, H, W) probabilities)."""
    _, torch, _, F = _import()
    n, k, h, w = logits.shape
    prob = F.softmax(logits.reshape(n, k, h * w), dim=-1).reshape(n, k, h, w)
    xs = (torch.arange(w, dtype=prob.dtype, device=prob.device) + 0.5) / w
    ys = (torch.arange(h, dtype=prob.dtype, device=prob.device) + 0.5) / h
    x = (prob.sum(dim=2) * xs).sum(dim=-1)
    y = (prob.sum(dim=3) * ys).sum(dim=-1)
    return torch.stack([x, y], dim=-1), prob


def peak_argmax(prob):
    """(N, K, H, W) probabilities -> (N, K, 2) coordinates in [0, 1], averaged near each peak only.

    With two grids on a page a heatmap has two peaks, and the mean of all of it
    lies between the grids.
    """
    _, torch, _, _ = _import()
    n, k, h, w = prob.shape
    peak = prob.reshape(n, k, h * w).argmax(dim=-1)
    xs = torch.arange(w, dtype=prob.dtype, device=prob.device)
    ys = torch.arange(h, dtype=prob.dtype, device=prob.device)
    near_x = (xs - (peak % w).to(prob.dtype)[..., None]).abs() <= PEAK_RADIUS
    near_y = (ys - torch.div(peak, w, rounding_mode="floor").to(prob.dtype)[..., None]).abs() <= PEAK_RADIUS
    near = prob * near_x[..., None, :].to(prob.dtype) * near_y[..., :, None].to(prob.dtype)
    total = near.sum(dim=(-2, -1))
    x = (near.sum(dim=2) * (xs + 0.5)).sum(dim=-1) / total / w
    y = (near.sum(dim=3) * (ys + 0.5)).sum(dim=-1) / total / h
    return torch.stack([x, y], dim=-1)


def turns_from_places(inside, places, corners):
    """(N, 4) logits of the turns, from where each position says it is in the grid.

    inside: (N, H, W) in [0, 1]; places: (N, 2, H, W), 0 to 1 along the reader's
    rows and columns; corners: (N, 4, 2) as the image shows them, in [0, 1].
    The best affine map from the image to these places says where the corners are
    in the grid. Each turn expects them elsewhere.
    """
    _, torch, _, _ = _import()
    n, h, w = inside.shape
    x = ((torch.arange(w, dtype=inside.dtype, device=inside.device) + 0.5) / w)[None, None, :]
    y = ((torch.arange(h, dtype=inside.dtype, device=inside.device) + 0.5) / h)[None, :, None]
    weight = inside / inside.sum((1, 2), keepdim=True).clamp_min(1e-3)

    def mean(value):
        return (weight * value).sum((1, 2))

    mx, my = mean(x), mean(y)
    dx, dy = x - mx[:, None, None], y - my[:, None, None]
    xx, xy, yy = mean(dx * dx) + 1e-4, mean(dx * dy), mean(dy * dy) + 1e-4
    det = xx * yy - xy * xy
    cx, cy = corners[..., 0] - mx[:, None], corners[..., 1] - my[:, None]
    # Corners (reader's TL, TR, BR, BL) in the grid; the image's corner k is the reader's k - turn.
    expected = torch.tensor([[0.0, 1, 1, 0], [0, 0, 1, 1]], dtype=inside.dtype, device=inside.device)
    far = 0
    for axis in range(2):
        value = places[:, axis]
        px, py = mean(value * dx), mean(value * dy)
        along_x, along_y = (px * yy - py * xy) / det, (py * xx - px * xy) / det
        at = mean(value)[:, None] + along_x[:, None] * cx + along_y[:, None] * cy
        far = far + torch.stack([(at - expected[axis].roll(turn)).square().sum(1) for turn in range(4)], 1)
    return -PLACES_SHARPNESS * far


def create_corner_model(arch: str = "heatmap", pretrained: bool = True):
    timm, torch, nn, F = _import()
    if arch == "heatmap":
        backbone = timm.create_model(
            "mobilenetv3_small_100", pretrained=pretrained, features_only=True, out_indices=(1, 2, 3, 4),
        )
        return _heatmap_model(backbone, backbone.feature_info.channels(), FPN_CHANNELS)

    if arch.startswith("tiny_"):
        spec, _, suffix = arch[len("tiny_"):].partition("_")
        widths = [int(w) for w in spec.split("-")]
        if len(widths) != 4 or suffix not in ("", "ctx", "ctx_cells"):
            raise ValueError(f"{arch}: expected tiny_<w4>-<w8>-<w16>-<w32>[_ctx[_cells]]")
        return _heatmap_model(
            _tiny_backbone(widths, context=suffix.startswith("ctx")), widths, TINY_FPN_CHANNELS, suffix.endswith("cells"))

    raise ValueError(f"Unknown corner model arch: {arch} (expected one of {ARCHS})")


def _tiny_backbone(widths: list[int], context: bool = False):
    """Features at strides 4, 8, 16 and 32, as the timm backbone returns them."""
    _, _, nn, _ = _import()
    from backend.cv.digit_cnn_arch import _conv_bn_relu

    class Context(nn.Module):
        """Dilated separable convs and the image's mean feature, in a quarter-width bottleneck, added back."""

        def __init__(self, ch: int):
            super().__init__()
            mid = ch // 4
            self.reduce = nn.Sequential(nn.Conv2d(ch, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True))
            self.dilated = nn.ModuleList(nn.Sequential(
                nn.Conv2d(mid, mid, 3, padding=d, dilation=d, groups=mid, bias=False),
                nn.BatchNorm2d(mid),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid, mid, 1, bias=False),
                nn.BatchNorm2d(mid),
                nn.ReLU(inplace=True),
            ) for d in (2, 4))
            self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(mid, mid, 1), nn.ReLU(inplace=True))
            self.expand = nn.Conv2d(mid, ch, 1)

        def forward(self, x):
            y = self.reduce(x)
            for conv in self.dilated:
                y = y + conv(y)
            return x + self.expand(y + self.pool(y))

    class TinyBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(*_conv_bn_relu(3, 16, separable=False, stride=2))
            stages, in_ch = [], 16
            for width in widths:
                stages.append(nn.Sequential(
                    *_conv_bn_relu(in_ch, width, separable=True, stride=2),
                    *_conv_bn_relu(width, width, separable=True),
                ))
                in_ch = width
            self.stages = nn.ModuleList(stages)
            self.context = Context(widths[-1]) if context else nn.Identity()

        def forward(self, x):
            features, x = [], self.stem(x)
            for stage in self.stages:
                x = stage(x)
                features.append(x)
            features[-1] = self.context(features[-1])
            return features

    return TinyBackbone()


def _heatmap_model(backbone, channels, fpn_channels: int, cells: bool = False):
    """An FPN from `backbone`'s strides 4-32 features to one heatmap per corner at stride 4."""
    _, torch, nn, F = _import()
    from backend.cv.digit_cnn_arch import _conv_bn_relu

    class CornerCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.lateral = nn.ModuleList(nn.Conv2d(c, fpn_channels, 1) for c in channels)
            self.head = nn.Sequential(
                nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
                nn.BatchNorm2d(fpn_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(fpn_channels, 4, 1),
            )
            if cells:  # at stride 8: inside, two places, and the size's votes with their weight
                self.places = positions(3 + len(SIZES) + 1)
            else:
                self.turns = positions(4 + 1)  # at stride 8: four votes and their weight
                self.size = nn.Sequential(  # of the whole image
                    nn.Linear(2 * channels[-1], 64),
                    nn.ReLU(inplace=True),
                    nn.Linear(64, len(SIZES)),
                )

        def logits(self, x):
            """(per-corner heatmaps at stride 4, turns, size, places), all as logits but the places.

            Places are (N, 3, H, W) at stride 8, the logit of being inside and where; None without `cells`.
            """
            features = self.backbone(x)
            y = self.lateral[-1](features[-1])
            for feature, lateral in zip(reversed(features[:-1]), reversed(self.lateral[:-1])):
                y = F.interpolate(y, size=feature.shape[-2:], mode="bilinear", align_corners=False)
                y = y + lateral(feature)
                if feature is features[1]:
                    local = (self.places if cells else self.turns)(torch.cat([feature, y], dim=1))
            heatmaps = self.head(y)
            if not cells:
                deep = features[-1]
                size = self.size(torch.cat([deep.mean((2, 3)), deep.amax((2, 3))], dim=1))
                return heatmaps, voted(local), size, None
            places = local[:, :3].float()
            corners = peak_argmax(soft_argmax(heatmaps.detach().float())[1])
            turns = turns_from_places(places[:, 0].sigmoid(), places[:, 1:], corners)
            return heatmaps, turns, voted(local[:, 3:]), places

        def forward(self, x):
            heatmaps, turns, size, _ = self.logits(x)
            _, prob = soft_argmax(heatmaps)
            return peak_argmax(prob).flatten(1), turns.softmax(1), size.softmax(1)

    def positions(outputs: int):
        """`outputs` numbers for each position at stride 8, from what it and its neighbours look like."""
        return nn.Sequential(
            *_conv_bn_relu(channels[1] + fpn_channels, 64, separable=True),
            *_conv_bn_relu(64, 64, separable=True),
            nn.Conv2d(64, outputs, 1),
        )

    def voted(votes):
        """(N, K + 1, H, W): K votes of each position and their weight -> (N, K)."""
        votes = votes.flatten(2)
        return (votes[:, :-1] * votes[:, -1:].softmax(-1)).sum(-1)

    return CornerCNN()
