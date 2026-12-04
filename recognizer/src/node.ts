// Loads the recognizer in Node: the release gate runs the code the site ships.

import { readFileSync, realpathSync } from 'node:fs';
import { basename } from 'node:path';
import * as ort from 'onnxruntime-web';
import cvFactory from '../opencv/wasm/opencv_js.mjs';
import { setOpenCV } from './cv.ts';
import { modelOf, type Model, type Models } from './model.ts';

export async function loadOpenCV(): Promise<void> {
  setOpenCV(await cvFactory());
}

async function loadModel(path: string): Promise<Model> {
  const real = realpathSync(path); // the release symlink; the weights are named after its target
  const data = `${basename(real)}.data`;
  const session = await ort.InferenceSession.create(readFileSync(real), {
    executionProviders: ['wasm'],
    externalData: [{ path: data, data: readFileSync(`${real}.data`) }],
  });
  return modelOf(session, ort.Tensor);
}

export async function loadModels(paths: Record<keyof Models, string>): Promise<Models> {
  ort.env.wasm.numThreads = 1;
  return {
    digit: await loadModel(paths.digit),
    digit16: await loadModel(paths.digit16),
    corner: await loadModel(paths.corner),
  };
}
