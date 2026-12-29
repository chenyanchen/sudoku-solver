// Port of read_image in backend/api/routes.py.

import { opencv, scopedAsync, warpGrid, type Mat, type Quad } from './cv.ts';
import { readCages, rulesShown } from './cage.ts';
import { findGrid } from './grid.ts';
import type { Models } from './model.ts';
import { CELL_PX, readDigits, type DigitReading } from './digits.ts';
import { CLASSIC, isSize, type Rules } from './solver.ts';

export interface GridReading {
  digits: DigitReading;
  detector: 'grid_cnn';
  rules: Rules | null; // null: lines and sums that do not fit together
  corners: Quad; // from the reader's top left, in the image scaled to MAX_READ_SIDE
}

export const MAX_READ_SIDE = 2560;
const CAGE_SIZES = new Set([6, 9]); // the Cage CNN learned these

/** The reading of a BGR image; null if the Grid CNN sees no grid of a
 * size that is read. Whether the givens have a solution is asked afterwards (solver.ts). */
export async function readImage(models: Models, image: Mat): Promise<GridReading | null> {
  const cv = opencv();
  return scopedAsync(async (s) => {
    const scale = MAX_READ_SIDE / Math.max(image.rows, image.cols);
    let fitted = image;
    if (scale < 1) {
      fitted = s.mat();
      cv.resize(image, fitted, new cv.Size(0, 0), scale, scale, cv.INTER_AREA);
    }
    const view = await findGrid(models.grid, fitted);
    if (!view || !isSize(view.size)) return null;
    const { corners, size } = view;
    const warped = s.own(warpGrid(fitted, corners, CELL_PX * size));
    const digits = await readDigits(models.digit, warped, size);
    const rules = CAGE_SIZES.has(size) ? rulesShown(await readCages(models.cage, fitted, corners, size)) : CLASSIC;
    return { digits, rules, detector: 'grid_cnn' as const, corners };
  });
}
