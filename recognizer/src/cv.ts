// OpenCV (Wasm). Its Mats are not garbage collected: everything made in a
// `scoped` call is deleted when it returns, except a Mat given to `keep`.

import type * as OpenCV from '@techstark/opencv-js';

export type CV = typeof OpenCV;
export type Mat = OpenCV.Mat;
export type Point = [x: number, y: number];
export type Quad = [Point, Point, Point, Point]; // TL, TR, BR, BL

let module: CV | undefined;

export function setOpenCV(cv: CV): void {
  module = cv;
}

export function opencv(): CV {
  if (!module) throw new Error('OpenCV is not loaded');
  return module;
}

interface Deletable {
  delete(): void;
}

export class Scope {
  #owned: Deletable[] = [];

  /** Delete `item` when the scope ends. */
  own<T extends Deletable>(item: T): T {
    this.#owned.push(item);
    return item;
  }

  mat(): Mat {
    return this.own(new (opencv().Mat)());
  }

  /** Let `item` outlive the scope; the caller deletes it. */
  keep<T extends Deletable>(item: T): T {
    this.#owned = this.#owned.filter((owned) => owned !== item);
    return item;
  }

  end(): void {
    for (const item of this.#owned) item.delete();
    this.#owned = [];
  }
}

export function scoped<T>(body: (s: Scope) => T): T {
  const scope = new Scope();
  try {
    return body(scope);
  } finally {
    scope.end();
  }
}

export async function scopedAsync<T>(body: (s: Scope) => Promise<T>): Promise<T> {
  const scope = new Scope();
  try {
    return await body(scope);
  } finally {
    scope.end();
  }
}

/** A rows x cols kernel of ones. */
export function ones(s: Scope, rows: number, cols: number): Mat {
  const cv = opencv();
  return s.own(new cv.Mat(rows, cols, cv.CV_8UC1, new cv.Scalar(1)));
}

export function morph(s: Scope, src: Mat, op: 'open' | 'close' | 'dilate' | 'erode', kernel: Mat): Mat {
  const cv = opencv();
  const out = s.mat();
  if (op === 'dilate') cv.dilate(src, out, kernel);
  else if (op === 'erode') cv.erode(src, out, kernel);
  else cv.morphologyEx(src, out, op === 'open' ? cv.MORPH_OPEN : cv.MORPH_CLOSE, kernel);
  return out;
}

/** A BGR image in gray. */
export function toGray(s: Scope, image: Mat): Mat {
  const cv = opencv();
  const gray = s.mat();
  cv.cvtColor(image, gray, cv.COLOR_BGR2GRAY);
  return gray;
}

export function inverted(s: Scope, src: Mat): Mat {
  const out = s.mat();
  opencv().bitwise_not(src, out);
  return out;
}

export function quadMat(s: Scope, quad: Quad): Mat {
  const cv = opencv();
  return s.own(cv.matFromArray(4, 1, cv.CV_32FC2, quad.flat()));
}

export function perspective(s: Scope, from: Quad, to: Quad): Mat {
  return s.own(opencv().getPerspectiveTransform(quadMat(s, from), quadMat(s, to)));
}

/** The quad of `image` as a side x side square; the caller deletes it. */
export function warpGrid(image: Mat, corners: Quad, side = 450): Mat {
  const cv = opencv();
  return scoped((s) => {
    const end = side - 1;
    const warped = s.mat();
    const matrix = perspective(s, corners, [[0, 0], [end, 0], [end, end], [0, end]]);
    cv.warpPerspective(image, warped, matrix, new cv.Size(side, side));
    return s.keep(warped);
  });
}

/** Copy of a rectangle of `src`, so that filters do not see past its edges. */
export function crop(s: Scope, src: Mat, x: number, y: number, w: number, h: number): Mat {
  const view = src.roi(new (opencv().Rect)(x, y, w, h));
  const copy = s.own(view.clone());
  view.delete();
  return copy;
}

/** Number of non-zero pixels per row (or per column) of a binary mask. */
export function countPerRow(mask: Mat, x0 = 0, x1 = mask.cols): Float64Array {
  const { data, cols, rows } = mask;
  const counts = new Float64Array(rows);
  for (let y = 0; y < rows; y++) {
    let n = 0;
    for (let x = x0; x < x1; x++) if (data[y * cols + x]) n++;
    counts[y] = n;
  }
  return counts;
}

export function countPerColumn(mask: Mat, y0 = 0, y1 = mask.rows): Float64Array {
  const { data, cols } = mask;
  const counts = new Float64Array(cols);
  for (let y = y0; y < y1; y++) {
    for (let x = 0; x < cols; x++) if (data[y * cols + x]) counts[x]++;
  }
  return counts;
}
