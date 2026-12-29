"""Shared CNN model architecture for Sudoku digit classification."""

from __future__ import annotations


def create_model(arch: str, num_classes: int):
    import torch.nn as nn

    if arch == "timm_mobilenetv3":
        try:
            import timm

            return timm.create_model(
                "mobilenetv3_small_100",
                pretrained=False,
                in_chans=1,
                num_classes=num_classes,
            )
        except Exception as exc:
            raise RuntimeError(
                "timm backbone requested but timm is not available"
            ) from exc

    if arch == "custom_small_cnn":

        class SudokuDigitCNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(1, 32, kernel_size=3, padding=1),
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    nn.Dropout(0.1),
                    nn.Conv2d(32, 64, kernel_size=3, padding=1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    nn.Dropout(0.1),
                    nn.Conv2d(64, 128, kernel_size=3, padding=1),
                    nn.BatchNorm2d(128),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                )
                self.classifier = nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Flatten(),
                    nn.Linear(128, 64),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.25),
                    nn.Linear(64, num_classes),
                )

            def forward(self, x):
                x = self.features(x)
                return self.classifier(x)

        return SudokuDigitCNN()

    if arch == "custom_cnn_v3":

        class _SE(nn.Module):
            """Squeeze-and-Excitation: channel attention."""

            def __init__(self, channels: int, reduction: int = 4):
                super().__init__()
                mid = max(channels // reduction, 4)
                self.pool = nn.AdaptiveAvgPool2d(1)
                self.fc = nn.Sequential(
                    nn.Linear(channels, mid),
                    nn.ReLU(inplace=True),
                    nn.Linear(mid, channels),
                    nn.Sigmoid(),
                )

            def forward(self, x):
                b, c, _, _ = x.shape
                w = self.fc(self.pool(x).view(b, c))
                return x * w.view(b, c, 1, 1)

        class _ResBlock(nn.Module):
            """Two-conv residual block with optional channel projection + SE."""

            def __init__(self, in_ch: int, out_ch: int):
                super().__init__()
                self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
                self.bn1 = nn.BatchNorm2d(out_ch)
                self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
                self.bn2 = nn.BatchNorm2d(out_ch)
                self.se = _SE(out_ch)
                self.skip = (
                    nn.Conv2d(in_ch, out_ch, 1, bias=False)
                    if in_ch != out_ch
                    else nn.Identity()
                )
                self.relu = nn.ReLU(inplace=True)

            def forward(self, x):
                identity = self.skip(x)
                out = self.relu(self.bn1(self.conv1(x)))
                out = self.bn2(self.conv2(out))
                out = self.se(out)
                return self.relu(out + identity)

        class SudokuDigitCNNv3(nn.Module):
            def __init__(self):
                super().__init__()
                # Stem: 5×5 conv for larger receptive field
                self.stem = nn.Sequential(
                    nn.Conv2d(1, 24, kernel_size=5, padding=2, bias=False),
                    nn.BatchNorm2d(24),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),  # 48→24
                )
                self.block2 = _ResBlock(24, 48)
                self.pool2 = nn.MaxPool2d(2)  # 24→12
                self.block3 = _ResBlock(48, 96)
                self.pool3 = nn.MaxPool2d(2)  # 12→6
                self.head = nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Flatten(),
                    nn.Dropout(0.25),
                    nn.Linear(96, num_classes),
                )

            def forward(self, x):
                x = self.stem(x)
                x = self.pool2(self.block2(x))
                x = self.pool3(self.block3(x))
                return self.head(x)

        return SudokuDigitCNNv3()

    if arch.startswith(("tiny_cnn_", "tiny_dsc_")):
        return _tiny_cnn(arch, num_classes)

    if arch.startswith(("grid_gray_", "grid_bgr_")):
        return _grid_reader(arch, num_classes)

    raise ValueError(f"Unknown architecture: {arch}")


def _tiny_cnn(arch: str, num_classes: int):
    """`tiny_cnn_16-32-64`: a stride-2 3×3 stem to 16 channels, then one 3×3
    conv per width, max-pooling 2× after each until 6×6 (from a 48×48 input).
    With explicit `p` (2× max-pool) tokens, e.g. `tiny_dsc_16-p-32-32-p-64-p-128`,
    the stem keeps full resolution and pools only where written.
    `tiny_dsc_` makes every conv after the stem depthwise separable.
    """
    import torch.nn as nn

    tokens = arch.split("_", 2)[2].split("-")
    separable = arch.startswith("tiny_dsc_")
    explicit = "p" in tokens
    if not explicit:  # stride-2 stem (48→24), then pool to 6×6 after the next two convs
        tokens = tokens[:1] + [t for i, w in enumerate(tokens[1:]) for t in ([w, "p"] if i < 2 else [w])]
    layers: list = []
    in_ch, stride = 1, 1 if explicit else 2
    for token in tokens:
        if token == "p":
            layers.append(nn.MaxPool2d(2))
            continue
        layers += _conv_bn_relu(in_ch, int(token), separable and in_ch > 1, stride)
        in_ch, stride = int(token), 1
    return nn.Sequential(
        *layers,
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Dropout(0.25),
        nn.Linear(in_ch, num_classes),
    )


def _grid_reader(arch: str, num_classes: int):
    """`grid_gray_16-p-32-32-p-64`: reads all cells of a grid at once, from raw pixels.

    The convolutions of `tiny_dsc_` see one cell each. The classifier sees that
    cell's features beside their mean and maximum over the grid: a small 3 is a
    given in a grid of small digits, and a pencil mark in a grid of large ones.

    Input: the (N, 48, 48, 3) uint8 BGR cells of one grid. What is done to the
    pixels (gray or not, scaling) is part of the model, so that training, Python
    and the browser cannot differ in it.
    """
    import torch
    import torch.nn as nn

    _, colour, widths = arch.split("_", 2)

    class GridReader(nn.Module):
        def __init__(self):
            super().__init__()
            layers, in_ch = [], 1 if colour == "gray" else 3
            for i, token in enumerate(widths.split("-")):
                if token == "p":
                    layers.append(nn.MaxPool2d(2))
                    continue
                layers += _conv_bn_relu(in_ch, int(token), separable=i > 0)
                in_ch = int(token)
            self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.classifier = nn.Sequential(
                nn.Linear(3 * in_ch, 64), nn.ReLU(inplace=True), nn.Dropout(0.25), nn.Linear(64, num_classes),
            )
            self.register_buffer("luma", torch.tensor([0.114, 0.587, 0.299]).view(1, 3, 1, 1), persistent=False)

        def forward(self, cells):
            return self.read_grids(cells, 1)

        def read_grids(self, cells, grids: int):
            """Logits of the cells of several grids of one size, one grid after the other."""
            x = cells.permute(0, 3, 1, 2).contiguous().float()
            if colour == "gray":
                x = (x * self.luma).sum(1, keepdim=True)
            features = self.features(x / 127.5 - 1)
            by_grid = features.view(grids, -1, features.shape[1])
            seen = torch.cat([by_grid.mean(1, keepdim=True), by_grid.amax(1, keepdim=True)], 2)
            seen = seen.expand(-1, by_grid.shape[1], -1)
            return self.classifier(torch.cat([by_grid, seen], 2).flatten(0, 1))

    return GridReader()


def _conv_bn_relu(in_ch: int, out_ch: int, separable: bool, stride: int = 1) -> list:
    import torch.nn as nn

    if separable:
        convs = [
            nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
        ]
    else:
        convs = [nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)]
    return [*convs, nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)]
