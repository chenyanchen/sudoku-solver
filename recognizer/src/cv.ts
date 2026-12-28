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
