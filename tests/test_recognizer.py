"""The browser recognizer's fixtures (recognizer/test) match this pipeline."""

import json
from pathlib import Path

import numpy as np
import pytest

from backend.cv.grid_detector import _fit_lines

FIXTURE = Path(__file__).resolve().parents[1] / "recognizer" / "test" / "fit_lines.json"


def test_fit_lines_fixture():
    for case in json.loads(FIXTURE.read_text()):
        seen = None if case["seen"] is None else np.array(case["seen"], bool)
        found = _fit_lines(
            np.array(case["peaks"], float), case["spacing"], case["count"], case["min_hits"],
            case["prior"], seen, case["phase"],
        )
        assert found == (case["result"] and pytest.approx(case["result"], abs=1e-9))
