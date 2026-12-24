// Port of backend/cv/corner_cnn_detector.py.

import { opencv, quadMat, scoped, scopedAsync, type Mat, type Point, type Quad } from './cv.ts';
import type { Model } from './model.ts';
import { rint } from './numeric.ts';

const INPUT_SIZE = 384;
const REFINE_MARGIN = 0.25; // of the quad's extent, on each side
const PAD_GRAY = 114;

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

/** Corners predicted again on a crop around `corners`, gray past the image's
 * edges: a corner that a screenshot cut off lies out there. Not always closer,
 * so callers keep both. */
export async function refineCorners(model: Model, image: Mat, corners: Quad): Promise<Quad | null> {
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
    const refined = await predictCorners(model, crop);
    return refined && (refined.map(([x, y]): Point => [f(x + x0), f(y + y0)]) as Quad);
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
