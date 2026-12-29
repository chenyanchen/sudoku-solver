// Port of backend/cv/cage_cnn.py: the cages, their sums and the regions that a grid shows.

import { opencv, perspective, scoped, type Mat, type Quad } from './cv.ts';
import type { Model } from './model.ts';
import { boxesOf, CLASSIC, type Cage, type Rules } from './solver.ts';

const PX = 64; // pixels per cell of the model's input (cage_cnn_arch.py)
const MARGIN = 16; // and around the grid

/** For each cell of a size x size grid, row by row: whether lines separate it from
 * its neighbours, and the sum in its corner (0: none). */
export interface CageReading {
  size: number;
  cages: { right: boolean[]; below: boolean[] };
  regions: { right: boolean[]; below: boolean[] };
  sums: number[];
}

/** The straightened grid with MARGIN pixels around it, PX per cell; the caller deletes it. */
function warpWithMargin(image: Mat, corners: Quad, size: number): Mat {
  const cv = opencv();
  return scoped((s) => {
    const [a, b] = [MARGIN, MARGIN + PX * size];
    const warped = s.mat();
    const matrix = perspective(s, corners, [[a, a], [b, a], [b, b], [a, b]]);
    cv.warpPerspective(image, warped, matrix, new cv.Size(a + b, a + b), cv.INTER_LINEAR, cv.BORDER_REPLICATE, new cv.Scalar());
    return s.keep(warped);
  });
}

/** What the model sees in the grid with these corners. */
export async function readCages(model: Model, image: Mat, corners: Quad, size: number): Promise<CageReading> {
  const warped = warpWithMargin(image, corners, size);
  const [side, pixels] = [warped.rows, Uint8Array.from(warped.data)];
  warped.delete();
  const [borders, logits] = await model(pixels, [1, side, side, 3]);
  const count = size * size;
  const lines = (channel: number, edge: (cell: number) => boolean) =>
    Array.from({ length: count }, (_, cell) => borders[channel * count + cell] > 0 || edge(cell));
  const last = (cell: number) => cell % size === size - 1; // the grid's edge
  const bottom = (cell: number) => cell >= count - size;
  const values = logits.length / count;
  const sums = Array.from({ length: count }, (_, cell) => {
    let best = 0;
    for (let v = 1; v < values; v++) if (logits[v * count + cell] > logits[best * count + cell]) best = v;
    return best;
  });
  return {
    size,
    cages: { right: lines(0, last), below: lines(1, bottom) },
    regions: { right: lines(2, last), below: lines(3, bottom) },
    sums,
  };
}

/** The areas that lines enclose, by their first cells; null if a line ends inside one. */
function areas({ right, below }: { right: boolean[]; below: boolean[] }, size: number): number[][] | null {
  const count = size * size;
  const areaOf = new Array<number>(count).fill(-1);
  const found: number[][] = [];
  for (let first = 0; first < count; first++) {
    if (areaOf[first] >= 0) continue;
    const cells = [first];
    areaOf[first] = found.length;
    for (const cell of cells) { // grows while it is walked
      const near: [number, boolean][] = [
        [cell + 1, right[cell]], [cell + size, below[cell]],
        [cell - 1, cell % size === 0 || right[cell - 1]], [cell - size, cell < size || below[cell - size]],
      ];
      for (const [next, line] of near) {
        if (line || areaOf[next] >= 0) continue;
        areaOf[next] = found.length;
        cells.push(next);
      }
    }
    found.push(cells.sort((a, b) => a - b));
  }
  for (let cell = 0; cell < count; cell++) {
    if (right[cell] && cell % size < size - 1 && areaOf[cell] === areaOf[cell + 1]) return null;
    if (below[cell] && cell < count - size && areaOf[cell] === areaOf[cell + size]) return null;
  }
  return found;
}

/** The rules that the lines and sums show; null if they do not fit together.
 *
 * An area without a sum is no cage: some apps stop drawing one that is filled
 * in. A grid without lines for regions has the usual boxes. Nothing is mended
 * here, and whether the sums add up is not asked. */
export function rulesShown({ size, cages, regions, sums }: CageReading): Rules | null {
  const [inCages, inRegions] = [areas(cages, size), areas(regions, size)];
  if (!inCages || !inRegions || (inRegions.length > 1 && inRegions.some((cells) => cells.length !== size))) return null;
  const found: Cage[] = [];
  for (const cells of inCages) {
    const totals = cells.map((cell) => sums[cell]).filter(Boolean);
    if (totals.length > 1 || (totals.length === 1 && cells.length > size)) return null;
    if (totals.length) found.push({ cells: cells.map((cell) => [Math.floor(cell / size), cell % size]), total: totals[0] });
  }
  const shown = Array.from({ length: size }, () => new Array<number>(size).fill(0));
  inRegions.forEach((cells, k) => cells.forEach((cell) => { shown[Math.floor(cell / size)][cell % size] = k; }));
  const usual = inRegions.length === 1 || String(shown) === String(boxesOf(size));
  if (!found.length && usual) return CLASSIC;
  return { ...(found.length ? { cages: found } : {}), ...(usual ? {} : { regions: shown }) };
}
