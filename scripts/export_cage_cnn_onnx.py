"""Export a Cage CNN checkpoint to ONNX: input `grids`, outputs `borders` and `sums` (cage_cnn_arch), for any grid size."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.cv.cage_cnn_arch import MARGIN, PX, create_cage_model  # noqa: E402
from scripts._onnx import strip_stack_traces  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu")
    model = create_cage_model(payload["arch"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    grids = lambda n: torch.randint(0, 256, (1, PX * n + 2 * MARGIN, PX * n + 2 * MARGIN, 3), dtype=torch.uint8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    n = torch.export.Dim("size", min=4, max=16)
    side = PX * n + 2 * MARGIN
    torch.onnx.export(model, (grids(9),), str(args.output), input_names=["grids"], output_names=["borders", "sums"],
                      dynamic_shapes=({1: side, 2: side},), opset_version=18, external_data=False)
    strip_stack_traces(args.output)

    import onnxruntime as ort

    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    for size in (6, 9):
        x = grids(size)
        for ours, theirs in zip(model(x), session.run(None, {"grids": x.numpy()})):
            if np.abs(ours.detach().numpy() - theirs).max() > 1e-3:
                raise SystemExit(f"The exported model differs at size {size}")
    print(f"Exported ONNX: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
