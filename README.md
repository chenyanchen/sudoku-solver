# Sudoku Solver

A universal Sudoku solver — from web uploads to real-time screen overlays, with a roadmap toward mobile and wearable devices.

**Try it: [sudokusolver.siliconseries.com](https://sudokusolver.siliconseries.com/)** ([中文](https://sudokusolver.siliconseries.com/zh/)) — upload a photo or screenshot, or type a puzzle in. [How it works](https://sudokusolver.siliconseries.com/how-it-works).

## How it works

A Grid CNN finds the grid's corners, which way up it is and its size → warp it flat → a Digit CNN reads the cells, and a Cage CNN the cages, sums and regions of a killer or jigsaw → solve the givens as read (backtracking), by the rules shown. Classic 6×6, 9×9 and 16×16 grids; killers and jigsaws of 6×6 and 9×9.

- **Site**: static pages on GitHub Pages. The image is read **in the browser** (`recognizer/`: TypeScript, OpenCV Wasm and ONNX Runtime Web, a port of the Python pipeline).
- **API**: afterwards a Cloudflare Worker (`worker/`) keeps the reading in D1 and the image in R2 (no IP address, no file name), as training data and for the public solve rate; a daily job moves the images to a private Hugging Face dataset. After each deploy, every upload is read again with the deployed release.
- **Python** (`backend/`): the reference pipeline that training, evaluation and the release gate use, plus a local FastAPI app, a macOS screen overlay (`screen_monitor/`) and a Label Studio ML backend (`ml_backend/`).

Current releases are in `models/releases/`, each with a `.meta.json` that says how it was trained and what its release gate read.

## Development

Python 3.13 with [uv](https://docs.astral.sh/uv/), Node 24.

```bash
uv sync --extra dev
export DIGIT_CNN_MODEL_PATH=models/releases/sudoku_digit_cnn.onnx
uv run pytest
uv run uvicorn backend.main:app --reload       # http://localhost:8000
cd recognizer && npm ci && npm run build        # the browser recognizer, for the local app
uv run python scripts/compare_recognizer.py     # browser vs Python on every labeled image
cd worker && npm ci && npm test
```

macOS screen overlay (needs Screen Recording permission):

```bash
uv run --extra screen python -m screen_monitor --debug
```

Training (`--extra ml`, locally or on Colab via `scripts/colab_train.py`), the release gate, data rules and versioning are in [AGENTS.md](AGENTS.md); progress on hard photos is in [docs/photo-solver-progress.md](docs/photo-solver-progress.md).

## Roadmap

- [x] **Image solver** — Upload a photo, detect grid (OpenCV), recognize digits, solve (backtracking)
- [x] **Digit CNN** — Self-trained (48×48 grayscale, ONNX)
- [x] **Killer and jigsaw** — cages, sums and regions read by a Cage CNN trained on synthetic grids
- [x] **Screen monitor** — macOS real-time overlay: capture screen, detect grid, show hints on blank cells
- [x] **In-browser recognition** — the site reads images on the device; Cloudflare Worker + D1 + R2 for records
- [ ] **Android app** — Camera-based detection, on-device recognition + solver
- [ ] **Wearable** — Sudoku-solving glasses: ultra-low-latency pipeline on edge NPU

## License

MIT
