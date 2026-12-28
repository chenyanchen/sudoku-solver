// Port of backend/cv/corner_cnn_detector.py.

import { opencv, quadMat, scoped, scopedAsync, type Mat, type Point, type Quad } from './cv.ts';
import type { Model } from './model.ts';
import { rint } from './numeric.ts';

const INPUT_SIZE = 384;
const SIZES = [0, 6, 9, 16]; // classes of the size output (corner_cnn_arch.py)
const REFINE_MARGIN = 0.25; // of the quad's extent, on each side
const PAD_GRAY = 114;

export interface GridView {
  corners: Quad; // TL, TR, BR, BL for an upright reader, in image coordinates
  size: number; // cells per side; 0 when the image shows no grid
}

interface Pass {
  corners: Quad; // TL, TR, BR, BL as the image shows them
  turns: Float32Array;
  sizes: Float32Array;
}

/** The grid in the image; null if the corners found are no quad. The model
 * sees the whole image, then a crop around the corners it found; both views
 * vote on the size and on the way up. */
export async function findGrid(model: Model, image: Mat): Promise<GridView | null> {
  const whole = await see(model, image);
  if (!whole) return null;
  const close = await seeAround(model, image, whole.corners);
  const vote = (of: 'turns' | 'sizes'): number => {
    const votes = close ? whole[of].map((p, i) => (p + close[of][i]) / 2) : whole[of];
    return votes.indexOf(Math.max(...votes));
  };
  const { corners } = close ?? whole;
  const turns = vote('turns'); // the corner that is the reader's top left
  return { corners: [0, 1, 2, 3].map((i) => corners[(i + turns) % 4]) as Quad, size: SIZES[vote('sizes')] };
}

/** One pass over an image, or null if its corners are no convex quad. */
async function see(model: Model, image: Mat): Promise<Pass | null> {
  const { blob, scale, left, top } = letterboxed(image);
  const [raw, turns, sizes] = await model(blob, [1, 3, INPUT_SIZE, INPUT_SIZE]);
  const f = Math.fround;
  const at = (value: number, pad: number, limit: number): number =>
    Math.max(0, Math.min(f(f(f(value * INPUT_SIZE) - pad) / f(scale)), limit - 1));
  const corners = [0, 1, 2, 3].map((i): Point => [
    at(raw[2 * i], left, image.cols), at(raw[2 * i + 1], top, image.rows),
  ]) as Quad;
  if (!raw.every(Number.isFinite)) return null;
  return scoped((s) => (opencv().isContourConvex(quadMat(s, corners)) ? { corners, turns, sizes } : null));
}

/** A pass over a crop around `corners`, gray past the image's edges: a corner
 * that a screenshot cut off lies out there. */
async function seeAround(model: Model, image: Mat, corners: Quad): Promise<Pass | null> {
  const xs = corners.map(([x]) => x);
  const ys = corners.map(([, y]) => y);
  const [minX, maxX, minY, maxY] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const f = Math.fround;
  const pad = f(REFINE_MARGIN * Math.max(f(maxX - minX), f(maxY - minY)));
  const x0 = Math.trunc(f(minX - pad));
  const y0 = Math.trunc(f(minY - pad));
  const x1 = Math.trunc(f(f(maxX + pad) + 1));
  const y1 = Math.trunc(f(f(maxY + pad) + 1));
  const { rows, cols } = image;
  return scopedAsync(async (s) => {
    const cv = opencv();
    const [left, top] = [Math.max(0, x0), Math.max(0, y0)];
    const [w, h] = [Math.min(cols, x1) - left, Math.min(rows, y1) - top];
    // The Wasm build has no copyMakeBorder.
    const crop = s.own(new cv.Mat(y1 - y0, x1 - x0, image.type(), new cv.Scalar(PAD_GRAY, PAD_GRAY, PAD_GRAY, 255)));
    const inside = s.own(crop.roi(new cv.Rect(left - x0, top - y0, w, h)));
    s.own(image.roi(new cv.Rect(left, top, w, h))).copyTo(inside);
    const pass = await see(model, crop);
    return pass && { ...pass, corners: pass.corners.map(([x, y]): Point => [f(x + x0), f(y + y0)]) as Quad };
  });
}

function letterboxed(image: Mat): { blob: Float32Array; scale: number; left: number; top: number } {
  const cv = opencv();
  const scale = INPUT_SIZE / Math.max(image.rows, image.cols);
  const w = rint(image.cols * scale);
  const h = rint(image.rows * scale);
  const left = rint((INPUT_SIZE - w) / 2 - 0.1);
  const top = rint((INPUT_SIZE - h) / 2 - 0.1);
  return scoped((s) => {
    const resized = s.mat();
    cv.resize(image, resized, new cv.Size(w, h), 0, 0, cv.INTER_LINEAR);
    const { data } = resized;
    // Planar RGB in [0, 1], padded with gray.
    const plane = INPUT_SIZE * INPUT_SIZE;
    const blob = new Float32Array(3 * plane).fill(PAD_GRAY / 255);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const from = 3 * (y * w + x);
        const to = (y + top) * INPUT_SIZE + x + left;
        blob[to] = data[from + 2] / 255;
        blob[plane + to] = data[from + 1] / 255;
        blob[2 * plane + to] = data[from] / 255;
      }
    }
    return { blob, scale, left, top };
  });
}
