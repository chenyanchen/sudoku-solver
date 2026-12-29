// Port of read_image in backend/api/routes.py.

import { opencv, scopedAsync, warpGrid, type Mat, type Quad } from './cv.ts';
import { findGrid } from './grid.ts';
import type { Models } from './model.ts';
import { CELL_PX, readDigits, type DigitReading } from './digits.ts';
import { isSize } from './solver.ts';

export interface GridReading {
  digits: DigitReading;
  detector: 'grid_cnn';
  corners: Quad; // from the reader's top left, in the image scaled to MAX_READ_SIDE
}

export const MAX_READ_SIDE = 2560;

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
    return { digits, detector: 'grid_cnn' as const, corners };
  });
}
