// Port of backend/cv/corner_cnn_detector.py.

import { opencv, quadMat, scoped, type Mat, type Point, type Quad } from './cv.ts';
import type { Model } from './model.ts';
import { rint } from './numeric.ts';

const INPUT_SIZE = 384;
const REFINE_MARGIN = 0.25; // of the quad's extent, on each side

/** The grid's corners in image coordinates, or null if not a convex quad. */
export async function predictCorners(model: Model, image: Mat): Promise<Quad | null> {
  const { blob, scale, left, top } = letterboxed(image);
  const raw = await model(blob, [1, 3, INPUT_SIZE, INPUT_SIZE]);
  const f = Math.fround;
  const at = (value: number, pad: number, limit: number): number =>
    Math.max(0, Math.min(f(f(f(value * INPUT_SIZE) - pad) / f(scale)), limit - 1));
  const corners = [0, 1, 2, 3].map((i): Point => [
    at(raw[2 * i], left, image.cols), at(raw[2 * i + 1], top, image.rows),
  ]) as Quad;
  if (!raw.every(Number.isFinite)) return null;
  return scoped((s) => (opencv().isContourConvex(quadMat(s, corners)) ? corners : null));
}

/** Corners predicted again on a crop around `corners`. Not always closer, so
 * callers keep both. */
export async function refineCorners(model: Model, image: Mat, corners: Quad): Promise<Quad | null> {
  const xs = corners.map(([x]) => x);
  const ys = corners.map(([, y]) => y);
  const [minX, maxX, minY, maxY] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const f = Math.fround;
  const pad = f(REFINE_MARGIN * Math.max(f(maxX - minX), f(maxY - minY)));
  const x0 = Math.trunc(Math.max(0, f(minX - pad)));
  const y0 = Math.trunc(Math.max(0, f(minY - pad)));
  const x1 = Math.trunc(Math.min(image.cols, f(f(maxX + pad) + 1)));
  const y1 = Math.trunc(Math.min(image.rows, f(f(maxY + pad) + 1)));
  const view = image.roi(new (opencv().Rect)(x0, y0, x1 - x0, y1 - y0));
  try {
    const refined = await predictCorners(model, view);
    return refined && (refined.map(([x, y]): Point => [f(x + x0), f(y + y0)]) as Quad);
  } finally {
    view.delete();
  }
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
    const blob = new Float32Array(3 * plane).fill(114 / 255);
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
