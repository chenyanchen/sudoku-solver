from __future__ import annotations

import pytest
import torch

from backend.cv.corner_cnn_arch import ARCHS, SIZES, create_corner_model, peak_argmax, soft_argmax


@pytest.mark.parametrize("arch", ARCHS)
def test_model_outputs_corners_turns_and_size(arch):
    model = create_corner_model(arch, pretrained=False).eval()

    with torch.no_grad():
        corners, turns, size = model(torch.randn(2, 3, 256, 256))

    assert corners.shape == (2, 8)
    assert ((corners >= 0) & (corners <= 1)).all()
    assert turns.shape == (2, 4) and size.shape == (2, len(SIZES))
    for probabilities in (turns, size):
        assert torch.allclose(probabilities.sum(1), torch.ones(2))


def test_soft_argmax_finds_a_sharp_peak():
    logits = torch.full((1, 1, 64, 64), -50.0)
    logits[0, 0, 16, 48] = 50.0  # row 16, column 48

    coords, prob = soft_argmax(logits)

    assert torch.allclose(coords[0, 0], torch.tensor([48.5 / 64, 16.5 / 64]), atol=1e-4)
    assert torch.isclose(prob.sum(), torch.tensor(1.0))


def test_peak_argmax_ignores_a_second_grid():
    logits = torch.full((1, 1, 64, 96), -50.0)
    logits[0, 0, 16, 48] = 10.0
    logits[0, 0, 16, 49] = 10.0
    logits[0, 0, 50, 48] = 9.9  # nearly as high: the mean of both is at row 32

    _, prob = soft_argmax(logits)

    assert torch.allclose(peak_argmax(prob)[0, 0], torch.tensor([49 / 96, 16.5 / 64]), atol=1e-4)


def test_tiny_model_takes_any_multiple_of_32():
    model = create_corner_model("tiny_16-32-64-128").eval()

    with torch.no_grad():
        corners, _, _ = model(torch.randn(1, 3, 384, 384))

    assert corners.shape == (1, 8)


@pytest.mark.parametrize("arch", ["tiny_16-32-64", "tiny_16-32-64-128_wide"])
def test_tiny_arch_needs_four_widths_and_a_known_suffix(arch):
    with pytest.raises(ValueError, match="expected tiny_"):
        create_corner_model(arch)
