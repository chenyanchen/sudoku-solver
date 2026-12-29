# Variants

`labels.json`: the real uploads of Sudoku variants, keyed by the first 8 hex digits of the image's SHA-256 (the images are in the private data lake, not here).

- `givens`: one string per row, 0 for an empty cell.
- `cages` (killer): each cage's `sum` and its `cells`, row-major indices 0–80, the cell showing the sum first.
- `regions` (jigsaw): one string per row, the region of each cell.

Labels hold what the image shows. The app of `5506ecc2` and `f1bd0707` stops drawing a cage once its cells are filled in, so `f1bd0707`, the same puzzle further on, has two cages fewer and three givens more: seven of its cells are in no cage.

Copied by eye from the straightened images on 2026-12-29 (`509a9fdb`: on 2026-10-29), then checked: no cell is in two cages, the cages of a puzzle with all of them drawn add up to 405, every region has nine cells, and each puzzle has one solution, the same for both photos. Report only: never train on these images.

`dev_labels.json`, in the same form: screenshots of killers from public sites (2026-10-29; images in `data/assets/variants_dev/`, in the data lake), to choose between models. `wikipedia-color.png` and `wikipedia-bw.png` render [Killersudoku_color.svg](https://commons.wikimedia.org/wiki/File:Killersudoku_color.svg) and [Killersudoku_bw.svg](https://commons.wikimedia.org/wiki/File:Killersudoku_bw.svg) (public domain).
