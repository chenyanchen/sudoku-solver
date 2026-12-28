"""Export trained Sudoku CNN checkpoint to ONNX format."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.cv.cell_extractor import CELL_PX, MARGIN
from backend.cv.digit_cnn_arch import create_model
from scripts._onnx import strip_stack_traces


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Sudoku CNN to ONNX")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "models" / "checkpoints" / "sudoku_digit_cnn.pt",
        help="PyTorch checkpoint path",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "models" / "releases" / "sudoku_digit_cnn_v3.2.onnx",
        help="Output ONNX path",
    )
    parser.add_argument("--opset", type=int, default=17)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    payload = torch.load(args.checkpoint, map_location="cpu")
    state_dict = payload["state_dict"]
    class_values = payload.get("class_values", list(range(10)))
    arch = payload["arch"]
    version = payload.get("version", "1.0.0")

    model = create_model(arch, num_classes=len(class_values))
    model.load_state_dict(state_dict)
    model.eval()

    side = CELL_PX - 2 * MARGIN
    dummy = torch.randint(0, 256, (81, side, side, 3), dtype=torch.uint8)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        (dummy,),
        str(args.output),
        input_names=["cells"],
        output_names=["logits"],
        dynamic_axes={"cells": {0: "cells"}, "logits": {0: "cells"}},
        opset_version=args.opset,
    )
    strip_stack_traces(args.output)

    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    for cells in (dummy, torch.randint(0, 256, (256, side, side, 3), dtype=torch.uint8)):  # 9x9, 16x16
        with torch.no_grad():
            expected = model(cells).numpy()
        actual = np.asarray(session.run(None, {"cells": cells.numpy()})[0])
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)

    sidecar = {
        "version": version,
        "class_values": class_values,
        "arch": arch,
        "best_score": payload.get("best_score"),
    }
    sidecar_path = args.output.with_suffix(".meta.json")
    with sidecar_path.open("w", encoding="utf-8") as f:
        json.dump(sidecar, f, ensure_ascii=False, indent=2)

    print(f"Exported ONNX: {args.output}")
    print(f"Exported metadata: {sidecar_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
