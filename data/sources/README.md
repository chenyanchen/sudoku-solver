# Images from public datasets

Images from sources our models were not made on. The uploads look alike: 85 % of the 791 of 2026-12-30 have one of five resolutions, so they say little about an app, a book or a phone that nobody has uploaded yet. These do.

| File | Images | From | Licence | Use |
|---|---|---|---|---|
| `wicht.json` | 200 | [wichtounet/sudoku_dataset](https://github.com/wichtounet/sudoku_dataset) v2, B. Wicht and J. Hennebert: newspapers, photographed with phones around 2012 | CC BY 4.0 | **never train**: a whole source kept out |
| `lexski-val.json` | 199 | [Lexski/sudoku-image-recognition](https://huggingface.co/datasets/Lexski/sudoku-image-recognition): screenshots of many apps, photos of paper | CC0 1.0 | choose between models |
| `lexski-test.json` | 194 | the same | CC0 1.0 | **report only**: do not look at its misreads, do not choose by it |
| `lexski-train.json` | 946 | the same | CC0 1.0 | training |

The uses were settled before any model read the images. `scripts/import_sources.py` made the files; a puzzle stays on one side, so 57 images of the 1,600 were left out, and 4 more whose digits a person cannot make out. The images are in the private data lake (`assets/sources_v1`, to `data/assets/sources_v1/<source>/`).

A label: `givens`, one string per row, 0 for a blank, what a player filled in included (GLOSSARY.md), and `corners` in reading order, relative to the image. On curved paper Lexski's corners lie a little outside the grid on purpose, so that nothing of it is cut off.

```bash
uv run python scripts/eval_sources.py                       # wicht and lexski-val, one line per source
uv run python scripts/eval_sources.py --source lexski-test  # only to report
```

Baseline, 2026-12-30: Grid CNN 20261230.1, Digit CNN 20261229.1, Cage CNN 20261229.1, trained without any of these images.

| Source | Exact | 95 % interval | Steady |
|---|---|---|---|
| `wicht` | 195 / 200 = 97.5 % | 94–99 % | 91.1 % |
| `lexski-val` | 160 / 199 = 80.4 % | 74–85 % | 73.5 % |
| `lexski-test` | 150 / 194 = 77.3 % | 71–83 % | 71.9 % |

`steady` is the share read exactly over eight slightly changed copies of each image. What `lexski-val` misses: mostly handwritten digits, then the corners of a board of wooden tiles, and a single pencil mark in the middle of its cell taken for a given.
