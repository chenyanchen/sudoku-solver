// Port of the OpenCV contour detector: grid_detector.py, preprocessor.py and
// opencv_detector.py.

import { morph, ones, opencv, scoped, toGray, warpGrid, type Mat, type Point, type Quad, type Scope } from './cv.ts';
import { snapToLattice, warpHasRegularLines } from './lattice.ts';

const MAX_FALLBACKS = 8;
const MAX_QUADS = 16;
// Thresholding and morphology use fixed pixel sizes, so no single scale suits
// every image; a copy this wide is tried after the image itself.
const DETECT_WIDTH = 1280;

/** Corners of the grid, or of the likeliest irregular quad; null without quads.
 * See OpenCVGridDetector. */
export function detectGrid(image: Mat): Quad | null {
  const pending: { scale: number; enhance: boolean; quads: Quad[] }[] = [];
  for (const [scale, enhance] of variants(image)) {
    const { grid, fallbacks } = withVariant(image, scale, enhance, findQuads);
    if (grid) return unscaled(grid, scale);
    if (fallbacks.length) pending.push({ scale, enhance, quads: fallbacks });
  }
  for (const { scale, enhance, quads } of pending) {
    const snapped = withVariant(image, scale, enhance, (img) => snapQuads(img, quads));
    if (snapped) return unscaled(snapped, scale);
  }
  return pending.length ? unscaled(pending[0].quads[0], pending[0].scale) : null;
}

function variants(image: Mat): [scale: number, enhance: boolean][] {
  const scales = [...new Set([1, DETECT_WIDTH / image.cols])];
  return [false, true].flatMap((enhance) => scales.map((scale): [number, boolean] => [scale, enhance]));
}

const unscaled = (quad: Quad, scale: number): Quad =>
  quad.map(([x, y]): Point => [Math.fround(x / Math.fround(scale)), Math.fround(y / Math.fround(scale))]) as Quad;

function withVariant<T>(image: Mat, scale: number, enhance: boolean, use: (img: Mat) => T): T {
  const cv = opencv();
  return scoped((s) => {
    let img = image;
    if (scale !== 1) {
      img = s.mat();
      cv.resize(image, img, new cv.Size(0, 0), scale, scale, scale < 1 ? cv.INTER_AREA : cv.INTER_CUBIC);
    }
    if (enhance) {
      const gray = toGray(s, img);
      const equalized = s.mat();
      s.own(new cv.CLAHE(4, new cv.Size(4, 4))).apply(gray, equalized);
      img = s.mat();
      cv.cvtColor(equalized, img, cv.COLOR_GRAY2BGR);
    }
    return use(img);
  });
}

/** The first quad whose warp has regular grid lines, else the irregular ones. */
function findQuads(image: Mat): { grid: Quad | null; fallbacks: Quad[] } {
  // A 3x3 box of a grid filling a small image can be under 10000 px².
  const minArea = Math.min(10000, 0.02 * image.rows * image.cols);
  return scoped((s) => {
    const fallbacks: Quad[] = [];
    for (const quad of quadCorners(s, lineInk(s, image), minArea).slice(0, MAX_QUADS)) {
      if (scoped((t) => warpHasRegularLines(t.own(warpGrid(image, quad))))) return { grid: quad, fallbacks };
      if (fallbacks.length < MAX_FALLBACKS) fallbacks.push(quad);
    }
    return { grid: null, fallbacks };
  });
}

/** An irregular quad is often a decorative frame around the grid, or a single
 * 3x3 box when the grid's outline merges with its surroundings. */
function snapQuads(image: Mat, quads: Quad[]): Quad | null {
  for (const quad of quads) {
    const snapped = snapToLattice(image, quad, 9) ?? snapToLattice(image, quad, 3);
    if (snapped) return snapped;
  }
  return null;
}

function lineInk(s: Scope, image: Mat): Mat {
  const cv = opencv();
  const blurred = s.mat();
  cv.GaussianBlur(toGray(s, image), blurred, new cv.Size(5, 5), 0);
  const thresh = s.mat();
  cv.adaptiveThreshold(blurred, thresh, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 11, 2);
  const kernel = ones(s, 3, 3);
  return morph(s, morph(s, morph(s, thresh, 'close', kernel), 'open', kernel), 'dilate', kernel);
}

/** Ordered corners of every 4-vertex contour >= minArea, largest first. */
function quadCorners(s: Scope, ink: Mat, minArea: number): Quad[] {
  const cv = opencv();
  const contours = s.own(new cv.MatVector());
  cv.findContours(ink, contours, s.mat(), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE);
  const quads: { area: number; quad: Quad }[] = [];
  for (let i = 0; i < contours.size(); i++) {
    scoped((t) => {
      const contour = t.own(contours.get(i));
      const area = cv.contourArea(contour);
      if (area < minArea) return;
      const approx = t.mat();
      cv.approxPolyDP(contour, approx, 0.02 * cv.arcLength(contour, true), true);
      if (approx.rows !== 4) return;
      const p = approx.data32S;
      quads.push({ area, quad: orderCorners([[p[0], p[1]], [p[2], p[3]], [p[4], p[5]], [p[6], p[7]]]) });
    });
  }
  return quads.sort((a, b) => b.area - a.area).map(({ quad }) => quad);
}

/** TL, TR, BR, BL. */
function orderCorners(corners: Quad): Quad {
  const byX = [...corners].sort((a, b) => a[0] - b[0]);
  const [tl, bl] = byX.slice(0, 2).sort((a, b) => a[1] - b[1]);
  const [tr, br] = byX.slice(2).sort((a, b) => a[1] - b[1]);
  return [tl, tr, br, bl];
}
