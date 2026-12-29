"""Cage CNN architecture: what a straightened grid shows of a variant's rules."""

from __future__ import annotations

PX = 64  # pixels per cell of its input
MARGIN = PX // 4  # and around the grid: some apps draw a cage's sum across the corner of its cell
MAX_SUM = 45
BORDERS = ("cage_right", "cage_below", "region_right", "region_below")


def create_cage_model(arch: str = "cage_16-24-48-64-96"):
    """`cage_<w2>-<w4>-<w8>-<w16>-<cell>`: channels at 1/2, 1/4, 1/8 and 1/16 of the input, and of a cell.

    Input: (N, side, side, 3) uint8 BGR grids of one size, side = PX * size + 2 * MARGIN.
    Output, as logits for each cell: `borders` (N, 4, size, size), whether a line of BORDERS
    separates it from its neighbour, and `sums` (N, MAX_SUM + 1, size, size), the number in its corner.

    Whether small digits are sums or pencil marks, and thick lines boxes or
    regions, shows in the grid as a whole: a cell is judged with its neighbours,
    and beside the mean and maximum over the grid.
    """
    import torch
    import torch.nn as nn

    from .digit_cnn_arch import _conv_bn_relu

    w2, w4, w8, w16, cell = (int(w) for w in arch.removeprefix("cage_").split("-"))

    class CageCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                *_conv_bn_relu(3, w2, False, stride=2), *_conv_bn_relu(w2, w4, True), nn.MaxPool2d(2),
                *_conv_bn_relu(w4, w8, True), *_conv_bn_relu(w8, w8, True), nn.MaxPool2d(2),
                *_conv_bn_relu(w8, w16, True), *_conv_bn_relu(w16, w16, True), nn.MaxPool2d(2),
                *_conv_bn_relu(w16, w16, True),
            )
            # One vector per cell that still knows what is where in it: 4 x 4 places of 16 pixels.
            self.cells = nn.Sequential(nn.Conv2d(w16, cell, 4, stride=4, bias=False), nn.BatchNorm2d(cell), nn.ReLU(inplace=True))
            self.around = nn.Sequential(*_conv_bn_relu(cell, cell, True), *_conv_bn_relu(cell, cell, True))
            self.head = nn.Sequential(nn.Conv2d(4 * cell, 128, 1), nn.ReLU(inplace=True), nn.Dropout(0.1),
                                      nn.Conv2d(128, len(BORDERS) + MAX_SUM + 1, 1))

        def forward(self, grids):
            x = grids.permute(0, 3, 1, 2).contiguous().float() / 127.5 - 1
            x = self.cells(self.features(x)[:, :, 1:-1, 1:-1])
            seen = torch.cat([x.mean((2, 3), keepdim=True), x.amax((2, 3), keepdim=True)], 1)
            out = self.head(torch.cat([x, self.around(x), seen.expand(-1, -1, x.shape[2], x.shape[3])], 1))
            return out[:, : len(BORDERS)], out[:, len(BORDERS):]

    return CageCNN()
