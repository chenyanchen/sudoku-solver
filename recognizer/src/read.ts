// Port of read_image in backend/api/routes.py.

import { opencv, scopedAsync, warpGrid, type Mat, type Quad } from './cv.ts';
import { findGrid } from './corner.ts';
import type { Models } from './model.ts';
import { CELL_PX, recognize, type Recognition } from './ocr.ts';

export interface GridReading {
  recognition: Recognition;
  detector: 'corner_cnn';
  corners: Quad; // from the reader's top left, in the image scaled to MAX_READ_SIDE
}

export const MAX_READ_SIDE = 2560;

/** The reading of a BGR image; null if the Corner CNN sees no 9x9 or 16x16
 * grid. Whether the givens have a solution is asked afterwards (solver.ts). */
export async function readImage(models: Models, image: Mat): Promise<GridReading | null> {
  const cv = opencv();
  return scopedAsync(async (s) => {
    const scale = MAX_READ_SIDE / Math.max(image.rows, image.cols);
    let fitted = image;
    if (scale < 1) {
      fitted = s.mat();
      cv.resize(image, fitted, new cv.Size(0, 0), scale, scale, cv.INTER_AREA);
    }
    const view = await findGrid(models.corner, fitted);
    if (!view || (view.size !== 9 && view.size !== 16)) return null;
    const { corners, size } = view;
    const warped = s.own(warpGrid(fitted, corners, CELL_PX * size));
    const recognition = await recognize(size === 16 ? models.digit16 : models.digit, warped, size);
    return { recognition, detector: 'corner_cnn' as const, corners };
  });
}
