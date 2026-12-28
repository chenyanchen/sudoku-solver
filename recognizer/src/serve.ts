// Reads images from stdin, writes readings to stdout: for the Python eval and
// release scripts. A request is three little-endian uint32 (width, height,
// byte length) and the BGR pixels; the reply is one line of JSON.

import { parseArgs } from 'node:util';
import { opencv } from './cv.ts';
import { loadModels, loadOpenCV } from './node.ts';
import { readImage } from './read.ts';

const releases = new URL('../../models/releases/', import.meta.url).pathname;
const { values } = parseArgs({
  options: {
    digit: { type: 'string', default: `${releases}sudoku_digit_cnn.onnx` },
    digit16: { type: 'string', default: `${releases}sudoku_digit_cnn_16x16.onnx` },
    corner: { type: 'string', default: `${releases}sudoku_corner_cnn.onnx` },
  },
});

await loadOpenCV();
const models = await loadModels(values);

const chunks: Buffer[] = [];
let buffered = 0;
const input = process.stdin[Symbol.asyncIterator]();

async function take(length: number): Promise<Buffer | null> {
  while (buffered < length) {
    const { value, done } = await input.next();
    if (done) return null;
    chunks.push(value);
    buffered += value.length;
  }
  const all = Buffer.concat(chunks);
  chunks.length = 0;
  chunks.push(all.subarray(length));
  buffered -= length;
  return all.subarray(0, length);
}

for (let head = await take(12); head; head = await take(12)) {
  const [width, height, length] = [0, 4, 8].map((at) => head!.readUInt32LE(at));
  const pixels = await take(length);
  if (!pixels) break;
  const cv = opencv();
  const image = new cv.Mat(height, width, cv.CV_8UC3);
  image.data.set(pixels);
  const start = performance.now();
  const reading = await readImage(models, image);
  const ms = performance.now() - start;
  image.delete();
  process.stdout.write(`${JSON.stringify({ ms, reading })}\n`);
}
