// ONNX models behind one function, so that the pipeline does not depend on
// how they are loaded.

import type { InferenceSession, Tensor } from 'onnxruntime-web';

/** The outputs, in the model's order. */
export type Model = (input: Float32Array | Uint8Array, dims: number[]) => Promise<Float32Array[]>;

export interface Models {
  digit: Model; // blank, 1-9
  digit16: Model; // blank, 1-16
  corner: Model; // corners, turns, size
}

type TensorClass = new (type: 'float32' | 'uint8', data: Float32Array | Uint8Array, dims: number[]) => Tensor;

export function modelOf(session: InferenceSession, TensorClass: TensorClass): Model {
  const [input] = session.inputNames;
  return async (data, dims) => {
    const tensor = new TensorClass(data instanceof Uint8Array ? 'uint8' : 'float32', data, dims);
    const results = await session.run({ [input]: tensor });
    tensor.dispose();
    return session.outputNames.map((name) => {
      const values = Float32Array.from(results[name].data as Float32Array);
      results[name].dispose();
      return values;
    });
  };
}
