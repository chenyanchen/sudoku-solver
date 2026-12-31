# AGENTS.md

Sudoku solver that reads a puzzle from an image (FastAPI web app, macOS screen overlay, Label Studio ML Backend). Python 3.13, `uv`. No linter or formatter is configured.

Pipeline: **Grid CNN (corners, way up, size) → warp 50 px per cell → `backend/cv/digits.read_digits()` (Digit CNN) → givens; the same corners → warp 64 px per cell and a margin → Cage CNN → rules (cages, regions) → solve → display**

Use the exact domain terms in `GLOSSARY.md` (`Grid CNN`, `Digit CNN`, `Cage CNN`, `recognition`, `givens`, `rules`, `cage`, `sum`, `region`, `reading`, `exact reading`, `misread`, `unique puzzle`, `ambiguous`, `unsolvable`, `release gate`, `test set`; not `OCR`). `README.md` is partly outdated—trust the code and this file over it.

## Commands

```bash
uv sync --extra dev          # pytest + labeling deps; other extras: ml, labeling, screen, viz
export DIGIT_CNN_MODEL_PATH=models/releases/sudoku_digit_cnn.onnx   # required by web app, monitors, tests

uv run pytest                                  # all tests (ml tests skipped without --extra ml)
uv run pytest tests/test_digits.py -k <name>   # single test
uv run uvicorn backend.main:app --reload       # local web app (http://localhost:8000)
uv run --extra screen python -m screen_monitor --debug
GRID_CNN_MODEL_PATH=models/releases/sudoku_grid_cnn.onnx uv run --extra labeling python -m ml_backend --port 9090
cd recognizer && npm run check && npm test && npm run build  # browser WASM/ONNX recognizer bundle
cd worker && npm test && npx wrangler deploy                 # Cloudflare Worker (D1 + R2) API
uv run --extra data python scripts/sync_data.py status --split train   # data lake sync, private Hugging Face dataset (train/testset/uploads/assets/<dir>)
uv run python scripts/colab_train.py --version <x.y.z>       # Digit CNN (--model grid-cnn or cage-cnn: the others): Colab CLI runtime, 3 random seeds, download, always stops; then gate here
```

Training, export, and release scripts (`scripts/{train,export,eval}_*.py`, `scripts/release_model.py`) must run from the **repo root** (keeps `mlruns/` paths relative) and refuse uncommitted changes unless `--allow-dirty` is passed.

## Architecture & Invariants

- **Recognition and solving are decoupled**: a reading is right when its givens are the ones in the image. Whether they have a solution is asked afterwards (`solve_givens`) and never chooses, scores or changes a reading. The solver may only point out repeated givens (`conflicts`) and sums that no digits reach (`doubtful_cages`), for the uploader to fix. Do not bring back a "unique solution" check into recognition, its training or its gate.
- **One way to read digits (`backend/cv/digits.py`)**: Shared by all front ends, training, and eval. Training and inference must share the cell preprocessing and the architectures in `backend/cv/{digit,grid,cage}_cnn_arch.py`.
- **Reading an image (`backend/api/routes.py: read_image`)**: images larger than `MAX_READ_SIDE` (2560px) scale down, then `GridCnn.find` looks at the whole image and at a crop around the corners it found. It returns the corners in **reading order** (the reader's top left first, however the photo is turned) and the size: 6, 9 or 16 is warped and read by the Digit CNN, one model for all (values the size does not have are masked: no letters in a 9×9 grid); 0 (no grid) is not read. The Digit CNN needs no 6×6 training images: its cells are those of a 9×9, and it reads 6×6 blocks cut from 9×9 uploads as well as whole ones. No OpenCV detection and no second attempt. OpenCV contours (`backend/cv/grid_detector.py`) remain for `screen_monitor/` and as proposals in labeling.
- **Variants (`backend/cv/cage_cnn.py`)**: for 6×6 and 9×9 grids the Cage CNN reads the lines around cages and regions, and the sums; `rules_shown` judges by all lines together whether there are cages, and regions other than the boxes (a few stray lines in a classic grid are noise), and puts those together as `Rules` without mending them. `CLASSIC`: neither cages nor regions. None: lines and sums that do not fit together, so the page shows the givens and says that the variant is not supported, never a classic solution. It learned from synthetic grids only (`scripts/synth_cage_cnn_data.py`) and from the real classic ones as grids without any. `scripts/eval_cage_cnn.py` scores real images: choose models by `dev` (public screenshots, `data/variants/dev_labels.json`) and `classic`; `uploads` (`data/variants/labels.json`) are for reporting only.
- **Solver (`backend/solver/backtracking.py`)**: classic puzzles, and those with `Rules`: 6×6 (boxes of two rows by three columns), 9×9 and 16×16 with a 100K-node budget (budget exhaustion counts as non-unique). Ambiguous puzzles still return a solution plus `undetermined` cells.
- **Web & deployment**:
  - **Browser recognition (`recognizer/`)**: TypeScript/WASM/ONNX port of `read_image` + `solver.ts` bundled into `static/recognizer/`. `frontend/app.js` runs recognition & solving in a module Web Worker and uploads readings/corrections to the Cloudflare Worker (`worker/`).
  - **Cloudflare Worker (`worker/`)**: Solves with the browser's `answer()` (`recognizer/src/solver.ts`), and stores readings/corrections/rescores in D1 (`sudoku-solver-db`, `worker/schema.sql`) and deduplicated uploads in R2 (`sudoku-solver-data` under `uploads/`). New images are kept within a budget (`MAX_DAILY_KEPT_BYTES`, `MAX_KEPT_BYTES` in `worker/wrangler.jsonc`: the endpoint is public and R2 has no spending limit); over it a reading is recorded with `image_kept = 0`; 1 is in R2, 2 archived. `/api/v1/stats` is cached for 10 minutes in D1. Apply `worker/schema.sql` before deploying a Worker that needs it. After each Pages deploy, `.github/workflows/pages.yml` archives the new uploads and rescores every one from the data lake with the deployed release (`backend/rescore.py`, through the Worker's `/api/v1/admin/` endpoints and its `ADMIN_TOKEN`, GitHub secret `RESCORE_TOKEN`) for the public solve rate.
  - `backend/i18n.py` renders `/` and `/zh/` locally and for GitHub Pages (`scripts/build_static_site.py`, triggered by `.github/workflows/pages.yml` on `frontend/`, `recognizer/`, `models/releases/`, `backend/i18n.py`, or the build script).
  - Do not add IP access logging (privacy policy). Keep ORT's CPU arena disabled and `backend/heap.py` intact when running the Python server.
- **Legacy code**: `camera_monitor/` and `backend/cv/yolo_detector.py` (plus YOLO scripts) are legacy—YOLO weights were removed; do not extend or imitate them.

## Data & Model Discipline

- **Test set (`data/testset/`)**: Report only—**never** train on it, tune to it, gate on it, or copy its images into `data/labels/` (`tests/test_testset.py` enforces separation).
- **Labels & corners (`data/labels/`)**: Corners are in reading order (the reader's top left first). Every entry in `sudoku_labels.json` must have ≥1 solution. Train only on human-reviewed corners (`sudoku_corners.csv`), never predicted corners. Synthetic datasets (`data/synth_*`) are training-only.
- **Release gate**: `scripts/release_model.py` requires the reading of every labeled image to be exact, without any cages or regions (`eval_recognition.py --strict`: the 9×9 and the 16×16 labels), and the browser recognizer to read each one as Python does (`scripts/compare_recognizer.py`, which `.github/workflows/test.yml` also runs on every change). Also verify `pytest` passes, and for Grid CNN and Cage CNN changes run `eval_recognition.py --strict` and `compare_recognizer.py` with `GRID_CNN_MODEL_PATH=<candidate>` or `CAGE_CNN_MODEL_PATH=<candidate>`.
- **Experiment hygiene**: Compare runs on one device (MPS vs CPU vs CUDA differs) across 3 random seeds (not 0/1/2), as seeds alone swing gate outcomes. The gate's labels are mostly training images, so it only catches regressions; compare models with `scripts/eval_sources.py --compare` on images from public sources (`data/sources/README.md` says what each may be used for: never train on `wicht`, never look at the misreads of `lexski-test`), and before a release with the live ones on every upload outside the test set.
- **Data lake & Colab training**: The private Hugging Face dataset `sudoku-solver-data` holds the originals under 4 isolated prefixes (`uploads/`, `datasets/train/`, `datasets/testset/`, `assets/<dir>.tar`), synced via `scripts/sync_data.py` (`HF_TOKEN` from the env or keychain service `sudoku-solver-hf`). R2 is only the inbox of new uploads: `scripts/archive_uploads.py` (daily in `.github/workflows/archive.yml`, and before each rescore) copies them to the lake unchanged and deletes them from R2 once the lake lists their SHA-256. Uploads keep their EXIF, GPS included: never make the dataset public or commit an upload to git with it. Colab GPU training: `scripts/colab_train.py` drives a runtime the Colab CLI creates (never borrow a browser notebook's), reads `HF_TOKEN` as `sync_data.py` does, copies the state of each seed here every ten minutes, goes on from it on a new runtime when one is lost (`--resume <run directory>` after the script itself ended), and imports the runs into local `mlruns/` for `release_model.py`; `notebooks/train_colab.ipynb` is the interactive fallback.
- **Versioning**: Training `MAJOR.MINOR.PATCH`; release `YYYYMMDD.N` via symlink `models/releases/<model>.onnx` + standalone `.meta.json` sidecar. Only the current release of each model stays in the tree (`release_model.py` deletes the one it replaces); older ones live in git history.

## Key Environment Variables

- `DIGIT_CNN_MODEL_PATH`: **required** for web app, tests, and monitors.
- `GRID_CNN_MODEL_PATH`, `CAGE_CNN_MODEL_PATH`: override (default: the `models/releases/` symlink). `ml_backend/` **requires** `GRID_CNN_MODEL_PATH` (and `.meta.json` sidecars alongside its models).
