"""CNN-based Sudoku digit reader using ONNX Runtime."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

DEFAULT_DIGIT_CNN_MODEL = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "releases"
    / "sudoku_digit_cnn.onnx"
)


class DigitCnn:
    """Reads the cells of a grid with a self-trained CNN exported to ONNX."""

    def __init__(self, model_path: str | os.PathLike[str], threads: int = 0):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"CNN model not found: {self.model_path}")
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # The arena keeps its peak (batches of 81 cells, 256 of them for
        # 16x16) for good; without it the web app idles ~150 MB smaller.
        sess_options.enable_cpu_mem_arena = False
        sess_options.intra_op_num_threads = threads  # 0: one per core
        self._session = ort.InferenceSession(
            str(self.model_path), sess_options=sess_options, providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name

        self._model_version = self.model_path.stem
        self._class_values = list(range(10))
        meta_path = self.model_path.resolve().with_suffix(".meta.json")
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self._model_version = meta.get("model_version") or meta.get("version") or self._model_version
            self._class_values = meta.get("class_values") or self._class_values

    @property
    def model_version(self) -> str:
        """Model version string."""
        return self._model_version

    def read(self, cells: np.ndarray) -> tuple[list[list[int]], dict[str, Any]]:
        """The most likely value of every cell of one grid (extract_cells), 0 for blank."""
        size = math.isqrt(len(cells))
        logits = self._session.run(None, {self._input_name: cells})[0]
        logits[:, np.array(self._class_values) > size] = -np.inf  # a 9x9 grid holds no letters
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp / exp.sum(axis=1, keepdims=True)
        best = probs.argmax(axis=1)
        values = [self._class_values[i] for i in best]
        confidences = probs[np.arange(len(cells)), best].tolist()
        given = [confidence for value, confidence in zip(values, confidences) if value != 0]
        metadata = {
            "average_confidence": float(np.mean(given)) if given else None,
            "engine": "cnn",
            "model_version": self.model_version,
            "cell_predictions": [
                {"index": i, "row": i // size, "col": i % size, "value": value, "confidence": confidence}
                for i, (value, confidence) in enumerate(zip(values, confidences))
            ],
        }
        return [values[i : i + size] for i in range(0, len(values), size)], metadata
