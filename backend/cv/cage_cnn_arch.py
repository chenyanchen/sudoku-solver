"""Cage CNN architecture: what a straightened grid shows of a variant's rules."""

from __future__ import annotations

PX = 64  # pixels per cell of its input
MARGIN = PX // 4  # and around the grid: some apps draw a cage's sum across the corner of its cell
MAX_SUM = 45
SIZES = (6, 9)  # grids it learned from
BORDERS = ("cage_right", "cage_below", "region_right", "region_below")


def create_cage_model(arch: str = "cage_16-32-64-96-96"):
    """`cage_<w2>-<w4>-<w8>-<w16>-<cell>`: channels at 1/2, 1/4, 1/8 and 1/16 of the input, and of a cell.

    Input: (N, side, side, 3) uint8 BGR grids of one size, side = PX * size + 2 * MARGIN.
    Output, as logits for each cell: `borders` (N, 4, size, size), whether a line of BORDERS
    separates it from its neighbour, and `sums` (N, MAX_SUM + 1, size, size), the number in its corner.

    Whether small digits are sums or pencil marks, and thick lines boxes or
    regions, shows in the grid as a whole: a cell is judged with its neighbours,
    and beside the mean and maximum over the grid. A line is judged from the two
    cells it would separate: some cages differ from the next by their colour only.
    A sum is read as its tens and its ones, so that every sum teaches the digits
    of the others, and from finer features: it is 12 to 20 pixels high.
    """
    import torch
    import torch.nn as nn

    from .digit_cnn_arch import _conv_bn_relu

    w2, w4, w8, w16, cell = (int(w) for w in arch.removeprefix("cage_").split("-"))
    tens, ones = zip((0, 0), *((s // 10, 1 + s % 10) for s in range(1, MAX_SUM + 1)))  # ones: 0 for no sum

    class CageCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.fine = nn.Sequential(
                *_conv_bn_relu(3, w2, False, stride=2), *_conv_bn_relu(w2, w4, True), nn.MaxPool2d(2),
                *_conv_bn_relu(w4, w8, True), *_conv_bn_relu(w8, w8, True), nn.MaxPool2d(2),
                *_conv_bn_relu(w8, w16, True), *_conv_bn_relu(w16, w16, True),
            )
            # One vector per cell that still knows what is where in it: 4 x 4 places of 16 pixels.
            self.cells = nn.Sequential(nn.MaxPool2d(2), *_conv_bn_relu(w16, w16, True))
            self.cell = nn.Sequential(nn.Conv2d(w16, cell, 4, stride=4, bias=False), nn.BatchNorm2d(cell), nn.ReLU(inplace=True))
            self.around = nn.Sequential(*_conv_bn_relu(cell, cell, True), *_conv_bn_relu(cell, cell, True))
            self.whole = nn.Sequential(nn.Conv2d(4 * cell, cell, 1, bias=False), nn.BatchNorm2d(cell), nn.ReLU(inplace=True))
            pair = lambda: nn.Sequential(nn.Conv2d(3 * cell, 64, 1), nn.ReLU(inplace=True), nn.Conv2d(64, 2, 1))
            self.right, self.below = pair(), pair()
            # 5 x 5 places of 8 pixels, from 8 pixels outside the cell's first corner.
            self.corner = nn.Sequential(nn.Conv2d(w16, w16 // 2, 1), nn.Conv2d(w16 // 2, cell, 5, stride=8, bias=False),
                                        nn.BatchNorm2d(cell), nn.ReLU(inplace=True))
            self.sums = nn.Sequential(nn.Dropout(0.1), nn.Conv2d(2 * cell, 128, 1), nn.ReLU(inplace=True),
                                      nn.Conv2d(128, max(tens) + 1 + max(ones) + 1, 1))
            self.register_buffer("tens", torch.tensor(tens), persistent=False)
            self.register_buffer("ones", torch.tensor(ones) + max(tens) + 1, persistent=False)

        def forward(self, grids):
            fine = self.fine(grids.permute(0, 3, 1, 2).contiguous().float() / 127.5 - 1)
            x = self.cell(self.cells(fine)[:, :, 1:-1, 1:-1])
            seen = torch.cat([x.mean((2, 3), keepdim=True), x.amax((2, 3), keepdim=True)], 1)
            x = self.whole(torch.cat([x, self.around(x), seen.expand(-1, -1, x.shape[2], x.shape[3])], 1))
            # The last column and row have themselves for a neighbour; that line is the grid's edge.
            right, below = torch.cat([x[..., 1:], x[..., -1:]], 3), torch.cat([x[:, :, 1:], x[:, :, -1:]], 2)
            right = self.right(torch.cat([x, right, (x - right).abs()], 1))
            below = self.below(torch.cat([x, below, (x - below).abs()], 1))
            digits = self.sums(torch.cat([self.corner(fine[:, :, 1:, 1:]), x], 1))
            borders = torch.stack([right[:, 0], below[:, 0], right[:, 1], below[:, 1]], 1)
            return borders, digits[:, self.tens] + digits[:, self.ones]

    return CageCNN()
