// Port of read_image in backend/api/routes.py. The unique solution is the
// acceptance test throughout: candidates are tried in order until one has it.

import { opencv, scopedAsync, warpGrid, type Mat, type Quad } from './cv.ts';
import { predictCorners, refineCorners } from './corner.ts';
import { givens, MIN_PUZZLE_GIVENS, type Recognition } from './decode.ts';
import { detectGrid } from './grid.ts';
import { snapToLattice, warpHasRegularLines } from './lattice.ts';
import type { Model, Models } from './model.ts';
import { CELL_PX, recognize } from './ocr.ts';

export type Detector = 'opencv' | 'corner_cnn';

export interface GridReading {
  recognition: Recognition;
  detector: Detector;
  corners: Quad; // in the image as read: scaled, and turned by `rotation`
  rotation: 0 | 90 | -90; // degrees clockwise
}

export const MAX_READ_SIDE = 2560;

/** The reading of a BGR image; null if no grid is found. */
export async function readImage(models: Models, image: Mat): Promise<GridReading | null> {
  const cv = opencv();
  return scopedAsync(async (s) => {
    const scale = MAX_READ_SIDE / Math.max(image.rows, image.cols);
    let fitted = image;
    if (scale < 1) {
      fitted = s.mat();
      cv.resize(image, fitted, new cv.Size(0, 0), scale, scale, cv.INTER_AREA);
    }
    const upright = await readUpright(models, fitted);
    if (upright && (upright.recognition.status === 'unique' || mayBeExact(upright.recognition))) return upright;
    // Phone photos of a phone are often taken sideways. A turned reading is
    // kept only if unique, which sideways digits never are by chance.
    for (const [code, rotation] of [[cv.ROTATE_90_COUNTERCLOCKWISE, -90], [cv.ROTATE_90_CLOCKWISE, 90]] as const) {
      const turned = await scopedAsync(async (t) => {
        const image = t.mat();
        cv.rotate(fitted, image, code);
        return readUpright(models, image);
      });
      if (turned?.recognition.status === 'unique') return { ...turned, rotation };
    }
    return upright;
  });
}

/** Reads the image as it stands: a 9x9 grid first; a 16x16 one wins only if
 * it solves uniquely or no 9x9 grid was found. */
async function readUpright(models: Models, image: Mat): Promise<GridReading | null> {
  const { reading, quads } = await read9(models, image);
  if (reading?.recognition.status === 'unique') return reading;
  const sixteen = await read16(models.digit16, image, quads);
  return sixteen && (sixteen.recognition.status === 'unique' || !reading) ? sixteen : reading;
}

interface Found {
  corners: Quad;
  detector: Detector;
}

async function readQuad(model: Model, image: Mat, { corners, detector }: Found, size = 9): Promise<GridReading> {
  return scopedAsync(async (s) => {
    const warped = s.own(warpGrid(image, corners, CELL_PX * size));
    return { recognition: await recognize(model, warped, size), detector, corners, rotation: 0 as const };
  });
}

/** Each quad as a whole 16x16 grid or one of its 4x4 boxes, snapped to the
 * lattice, or as it stands; the first unique reading, else the first snapped. */
async function read16(model: Model, image: Mat, quads: Found[]): Promise<GridReading | null> {
  let first: GridReading | null = null;
  for (const quad of quads) {
    for (const cells of [16, 4]) {
      const corners = snapToLattice(image, quad.corners, cells, 16);
      if (!corners) continue;
      const reading = await readQuad(model, image, { ...quad, corners }, 16);
      if (reading.recognition.status === 'unique') return reading;
      first ??= reading;
    }
    const reading = await readQuad(model, image, quad, 16);
    if (reading.recognition.status === 'unique') return reading;
  }
  return first;
}

/** The 9x9 reading, and the quads seen. See _read_9x9 in routes.py. */
async function read9(models: Models, image: Mat): Promise<{ reading: GridReading | null; quads: Found[] }> {
  const quads: Found[] = [];
  let found: GridReading | null = null;
  const contour = detectGrid(image);
  if (contour) {
    quads.push({ corners: contour, detector: 'opencv' });
    found = await readQuad(models.digit, image, quads[0]);
    if (found.recognition.status === 'unique') return { reading: found, quads };
  }
  let best = rank(image, found);

  let corners = await predictCorners(models.corner, image);
  if (!corners) return { reading: found, quads };
  quads.unshift({ corners, detector: 'corner_cnn' }); // a whole grid more often than OpenCV's quad
  let solved: GridReading | null = null;
  for (const refined of [false, true]) {
    if (refined) {
      corners = await refineCorners(models.corner, image, corners);
      if (!corners) break;
    }
    const second = await readCornerQuad(models.digit, image, corners);
    const { recognition } = second;
    if (recognition.status === 'unique') {
      // The refined reading wins only with the same solution and more givens.
      if (!solved) solved = second;
      else if (
        JSON.stringify(recognition.solution) === JSON.stringify(solved.recognition.solution)
        && givens(recognition.grid) > givens(solved.recognition.grid)
      ) return { reading: second, quads };
      continue;
    }
    const worth = rank(image, second);
    if (outranks(worth, best)) {
      found = second;
      best = worth;
    }
  }
  return { reading: solved ?? found, quads };
}

/** Corner CNN's quad, or the grid lattice fitted around it if that reads better. */
async function readCornerQuad(model: Model, image: Mat, corners: Quad): Promise<GridReading> {
  const reading = await readQuad(model, image, { corners, detector: 'corner_cnn' });
  if (reading.recognition.status === 'unique') return reading;
  const snappedTo = snapToLattice(image, corners, 9);
  if (!snappedTo) return reading;
  const snapped = await readQuad(model, image, { corners: snappedTo, detector: 'corner_cnn' });
  const better = snapped.recognition.status === 'unique' || outranks(rank(image, snapped), rank(image, reading));
  return better ? snapped : reading;
}

type Rank = [tier: number, givens: number];

/** How worth showing an unsolved reading is. */
function rank(image: Mat, reading: GridReading | null): Rank {
  if (!reading) return [0, 0];
  if (mayBeExact(reading.recognition)) return [2, 0];
  const warped = warpGrid(image, reading.corners);
  try {
    return warpHasRegularLines(warped) ? [1, 0] : [0, givens(reading.recognition.grid)];
  } finally {
    warped.delete();
  }
}

const outranks = (a: Rank, b: Rank): boolean => a[0] > b[0] || (a[0] === b[0] && a[1] > b[1]);

/** A non-unique reading that could still be the puzzle as printed. */
const mayBeExact = ({ status, grid }: Recognition): boolean =>
  status === 'ambiguous' && givens(grid) >= MIN_PUZZLE_GIVENS;
