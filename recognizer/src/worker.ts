// The recognizer as a module worker. Nothing is downloaded until the first
// recognition message, so a page may create the worker at once and call `solve`
// immediately without waiting for WASM/ONNX downloads.
//
//   {load: true}         -> {ready: ms} when it can read
//   {id, solve: Grid}    -> {id, solved: SolvePayload}
//   {id, file: Blob}     -> {id, ms, reading, preview, width, height, ocrModel} or {id, error}

/// <reference lib="webworker" />

import * as ort from 'onnxruntime-web/wasm';
import cvFactory from '../opencv/wasm/opencv_js.mjs';
import { opencv, scoped, setOpenCV, warpGrid, type Mat } from './cv.ts';
import { decodeImage } from './image.ts';
import { modelOf, type Model, type Models } from './model.ts';
import { MAX_READ_SIDE, readImage, type GridReading } from './read.ts';
import { isValidGrid, solve, solveUnique, undeterminedCells, type Grid } from './solver.ts';

/** Set by build.mjs: URLs relative to this script. */
declare const ASSETS: {
  opencv: string;
  ort: string;
  models: Record<keyof Models, { model: string; data: string; dataName: string; version: string | null }>;
};

declare const self: DedicatedWorkerGlobalScope;

const url = (asset: string) => new URL(asset, self.location.href).href;

async function bytes(asset: string): Promise<Uint8Array> {
  const response = await fetch(url(asset));
  if (!response.ok) throw new Error(`${response.status} for ${asset}`);
  return new Uint8Array(await response.arrayBuffer());
}

async function loadModel({ model, data, dataName }: (typeof ASSETS.models)['digit']): Promise<Model> {
  const [graph, weights] = await Promise.all([bytes(model), bytes(data)]);
  const session = await ort.InferenceSession.create(graph, {
    executionProviders: ['wasm'],
    externalData: [{ path: dataName, data: weights }],
  });
  return modelOf(session, ort.Tensor);
}

async function load(): Promise<Models> {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = { wasm: url(ASSETS.ort) };
  const opencvReady = cvFactory({ locateFile: () => url(ASSETS.opencv) }).then(setOpenCV);
  const [digit, digit16, corner] = await Promise.all([
    loadModel(ASSETS.models.digit), loadModel(ASSETS.models.digit16), loadModel(ASSETS.models.corner), opencvReady,
  ]);
  return { digit, digit16, corner };
}

let loading: Promise<Models> | null = null;

function loaded(): Promise<Models> {
  loading ??= load().catch((error) => {
    loading = null; // a failed download may work the next time
    throw error;
  });
  return loading;
}

function solveGrid(grid: unknown) {
  if (!isValidGrid(grid)) {
    return { success: false, original: grid, solved: null, status: 'invalid' as const };
  }
  const { solution: unique, count } = solveUnique(grid);
  const solved = unique ?? solve(grid);
  if (!solved) {
    return { success: false, original: grid, solved: null, status: 'no_solution' as const };
  }
  const undetermined = count > 1 ? undeterminedCells(grid, solved) : [];
  if (undetermined === null || undetermined.length > 0) {
    return { success: true, original: grid, solved, status: 'ambiguous' as const, undetermined };
  }
  return { success: true, original: grid, solved, status: 'solved' as const };
}

function renderPreview(image: Mat, reading: GridReading): { width: number; height: number; rgba: Uint8ClampedArray } {
  const cv = opencv();
  return scoped((s) => {
    const scale = MAX_READ_SIDE / Math.max(image.rows, image.cols);
    let fitted = image;
    if (scale < 1) {
      fitted = s.mat();
      cv.resize(image, fitted, new cv.Size(0, 0), scale, scale, cv.INTER_AREA);
    }
    let oriented = fitted;
    if (reading.rotation !== 0) {
      oriented = s.mat();
      cv.rotate(
        fitted,
        oriented,
        reading.rotation === 90 ? cv.ROTATE_90_CLOCKWISE : cv.ROTATE_90_COUNTERCLOCKWISE,
      );
    }
    const side = 450;
    const warped = s.own(warpGrid(oriented, reading.corners, side));
    const rgba = s.mat();
    cv.cvtColor(warped, rgba, cv.COLOR_BGR2RGBA);
    return { width: warped.cols, height: warped.rows, rgba: new Uint8ClampedArray(rgba.data) };
  });
}

async function answer({ id, file }: { id?: number; file?: Blob }): Promise<void> {
  const start = performance.now();
  try {
    const models = await loaded();
    if (!file) return self.postMessage({ ready: performance.now() - start });
    const image = await decodeImage(file);
    try {
      const width = image.cols;
      const height = image.rows;
      const reading = await readImage(models, image);
      const ms = performance.now() - start;
      const preview = reading ? renderPreview(image, reading) : null;
      const size = reading?.recognition.grid.length ?? 9;
      const ocrModel = size === 16 ? ASSETS.models.digit16.version : ASSETS.models.digit.version;
      const transfer = preview ? [preview.rgba.buffer] : [];
      self.postMessage({ id, reading, preview, width, height, ms, ocrModel }, transfer);
    } finally {
      image.delete();
    }
  } catch (error) {
    self.postMessage({ id, error: String(error) });
  }
}

// One recognition at a time: OpenCV's heap holds the images being read.
// Pure-TS `solve` requests bypass the queue and model downloads.
let queue = Promise.resolve();
self.onmessage = ({ data }: MessageEvent<{ id?: number; file?: Blob; load?: boolean; solve?: Grid }>) => {
  if (data && 'solve' in data) {
    self.postMessage({ id: data.id, solved: solveGrid(data.solve) });
    return;
  }
  queue = queue.then(() => answer(data));
};
