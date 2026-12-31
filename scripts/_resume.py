"""Training that goes on where it stopped, on another machine if need be.

After each epoch everything it needs is kept in one file: Colab takes a VM back
without warning, once after 51 of 60 epochs.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np


class Progress:
    """`parts` (model, optimizer, ...) as the file at `path` has them, if there is one.

    `epoch` is the last finished one, `run_id` the MLflow run to go on with (None:
    a new one), `kept` whatever else save() was given. The images of the epochs to
    come are drawn anew, not as an uninterrupted training would have drawn them.
    """

    def __init__(self, path: Path | None, seed: int, **parts):
        import torch

        self.path, self.parts = path, parts
        self.epoch, self.run_id, self.kept = 0, None, {}
        if path is None or not path.exists():
            return
        saved = torch.load(path, map_location="cpu", weights_only=False)  # written by save(), below
        self.epoch, self.run_id, self.kept = saved["epoch"], saved["run_id"], saved["kept"]
        for name, part in parts.items():
            part.load_state_dict(saved["parts"][name])
        if self.epoch:
            again = random.Random(f"{seed} {self.epoch}").randrange(2**32)
            random.seed(again)
            np.random.seed(again)
            torch.manual_seed(again)
            print(f"Going on after epoch {self.epoch}", flush=True)

    def save(self, epoch: int, run_id: str, **kept) -> None:
        if self.path is None:
            return
        import torch

        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = self.path.with_suffix(".new")  # a copy taken meanwhile must find a whole file
        torch.save({"epoch": epoch, "run_id": run_id, "kept": kept,
                    "parts": {name: part.state_dict() for name, part in self.parts.items()}}, new)
        os.replace(new, self.path)
