// Bundles the recognizer for browsers into dist/: recognizer.js (a module
// worker) and what it downloads, named by content so that it can be cached
// for good.

import { createHash } from 'node:crypto';
import { copyFileSync, mkdirSync, readFileSync, realpathSync, rmSync } from 'node:fs';
import { basename, extname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const path = (relative) => fileURLToPath(new URL(relative, import.meta.url));
const dist = path('dist');
rmSync(dist, { recursive: true, force: true });
mkdirSync(dist);

function asset(file, name) {
  const hash = createHash('sha256').update(readFileSync(file)).digest('hex').slice(0, 10);
  const named = `${name}-${hash}${extname(file)}`;
  copyFileSync(file, `${dist}/${named}`);
  return named;
}

function model(name) {
  const file = realpathSync(path(`../models/releases/sudoku_${name}.onnx`));
  const dataName = `${basename(file)}.data`;
  const metaPath = file.replace(/\.onnx$/, '.meta.json');
  let version = null;
  try {
    const meta = JSON.parse(readFileSync(metaPath, 'utf8'));
    version = meta.model_version ?? meta.version ?? null;
  } catch {
    // sidecar optional
  }
  return { model: asset(file, name), data: asset(`${file}.data`, name), dataName, version };
}

await build({
  entryPoints: [path('src/worker.ts')],
  outfile: `${dist}/recognizer.js`,
  bundle: true,
  minify: true,
  format: 'esm',
  target: 'es2022',
  external: ['module'], // opencv_js.mjs imports it only in Node
  define: {
    ASSETS: JSON.stringify({
      opencv: asset(path('opencv/wasm/opencv_js.wasm'), 'opencv'),
      ort: asset(path('node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm'), 'ort'),
      models: { digit: model('digit_cnn'), digit16: model('digit_cnn_16x16'), corner: model('corner_cnn') },
    }),
  },
});
