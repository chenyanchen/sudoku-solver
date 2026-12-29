// Port of backend/cv/cage_cnn.py: the cages, their sums and the regions that a grid shows.

import { opencv, perspective, scoped, type Mat, type Quad } from './cv.ts';
import type { Model } from './model.ts';
import { boxesOf, CLASSIC, type Cage, type Rules } from './solver.ts';

const PX = 64; // pixels per cell of the model's input (cage_cnn_arch.py)
const MARGIN = 16; // and around the grid
const NEARLY = 0.15; // the share of lines by which a classic grid may differ from one without cages and regions

/** For each cell, row by row: a line to its right, and one below it. */
interface Lines { right: boolean[]; below: boolean[] }

/** For each cell of a size x size grid, row by row: whether lines separate it from
 * its neighbours, and the sum in its corner (0: none). */
export interface CageReading {
  size: number;
  cages: Lines;
  regions: Lines;
  sums: number[];
}

/** The straightened grid with MARGIN pixels around it, PX per cell; the caller deletes it.
 *
 * An image with larger cells is shrunk first. Picking one pixel in three breaks
 * up the small digits of a photo, and others with every shift of the corners. */
function warpWithMargin(image: Mat, corners: Quad, size: number): Mat {
  const cv = opencv();
  return scoped((s) => {
    const [a, b] = [MARGIN, MARGIN + PX * size];
    const sides = corners.map(([x, y], i) => Math.hypot(x - corners[(i + 3) % 4][0], y - corners[(i + 3) % 4][1]));
    const scale = (PX * size) / Math.max(...sides);
    if (scale < 1) {
      const shrunk = s.mat();
      cv.resize(image, shrunk, new cv.Size(0, 0), scale, scale, cv.INTER_AREA);
      image = shrunk;
      corners = corners.map(([x, y]) => [(x + 0.5) * scale - 0.5, (y + 0.5) * scale - 0.5]) as Quad;
    }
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

/** Lines to the right and below each cell, where another area begins or the grid ends. */
function linesAround(areaOf: number[], size: number): Lines {
  return {
    right: areaOf.map((area, cell) => cell % size === size - 1 || area !== areaOf[cell + 1]),
    below: areaOf.map((area, cell) => cell >= areaOf.length - size || area !== areaOf[cell + size]),
  };
}

const unlike = (a: Lines, b: Lines) =>
  a.right.filter((line, cell) => line !== b.right[cell]).length + a.below.filter((line, cell) => line !== b.below[cell]).length;

const nearly = (lines: Lines, areaOf: number[], size: number) =>
  unlike(lines, linesAround(areaOf, size)) <= NEARLY * 2 * size * (size - 1);

/** The areas that lines enclose, by their first cells, and whether every line goes between two of them. */
function areas(lines: Lines, size: number): { found: number[][]; closed: boolean } {
  const { right, below } = lines;
  const areaOf = new Array<number>(size * size).fill(-1);
  const found: number[][] = [];
  for (let first = 0; first < areaOf.length; first++) {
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
  return { found, closed: unlike(lines, linesAround(areaOf, size)) === 0 };
}

/** The rules that the lines and sums show; null if they do not fit together.
 *
 * Whether a grid has cages, and regions other than the boxes, is judged by all
 * its lines together: a few stray ones in a grid that otherwise has none are
 * noise. Where there are cages or regions, nothing is mended. An area without a
 * sum is no cage: some apps stop drawing one that is filled in. A grid without
 * lines for regions has the usual boxes. Whether the sums add up is not asked. */
export function rulesShown({ size, cages, regions, sums }: CageReading): Rules | null {
  const boxes = boxesOf(size);
  let { found: inCages, closed } = areas(cages, size);
  if (inCages.length === 1 && nearly(cages, new Array<number>(size * size).fill(0), size)) inCages = [];
  else if (!closed) return null;
  let { found: inRegions, closed: whole } = areas(regions, size);
  if (!whole || (inRegions.length > 1 && inRegions.some((cells) => cells.length !== size))) {
    if (!nearly(regions, boxes.flat(), size)) return null;
    inRegions = [];
  }
  const found: Cage[] = [];
  for (const cells of inCages) {
    const inCage = cells.map((cell) => sums[cell]).filter(Boolean);
    if (inCage.length > 1 || (inCage.length === 1 && cells.length > size)) return null;
    if (inCage.length) found.push({ cells: cells.map((cell) => [Math.floor(cell / size), cell % size]), sum: inCage[0] });
  }
  const shown = Array.from({ length: size }, () => new Array<number>(size).fill(0));
  inRegions.forEach((cells, k) => cells.forEach((cell) => { shown[Math.floor(cell / size)][cell % size] = k; }));
  const usual = inRegions.length < 2 || String(shown) === String(boxes);
  if (!found.length && usual) return CLASSIC;
  return { ...(found.length ? { cages: found } : {}), ...(usual ? {} : { regions: shown }) };
}
