# Variants

`labels.json`: the real uploads of Sudoku variants, keyed by the first 8 hex digits of the image's SHA-256 (the images are in the private data lake, not here).

- `givens`: one string per row, 0 for an empty cell.
- `cages` (killer): each cage's `sum` and its `cells`, row-major indices 0–80, the cell showing the sum first.
- `regions` (jigsaw): one string per row, the region of each cell.

Copied by eye from the straightened images on 2026-12-29, then checked: the cages cover every cell once and add up to 405, every region has nine cells, and each puzzle has one solution. `5506ecc2` and `f1bd0707` are photos of the same puzzle. Report only: never train on these images.
