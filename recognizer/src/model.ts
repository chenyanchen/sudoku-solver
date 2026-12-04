// ONNX models behind one function, so that the pipeline does not depend on
// how they are loaded.

import type { InferenceSession, Tensor } from 'onnxruntime-web';

export type Model = (input: Float32Array, dims: number[]) => Promise<Float32Array>;

export interface Models {
  digit: Model; // blank, 1-9
  digit16: Model; // blank, 1-16
  corner: Model;
}

type TensorClass = new (type: 'float32', data: Float32Array, dims: number[]) => Tensor;

/** `session` as a Model returning its first output. */
export function modelOf(session: InferenceSession, TensorClass: TensorClass): Model {
  const [input] = session.inputNames;
  const [output] = session.outputNames;
  return async (data, dims) => {
    const tensor = new TensorClass('float32', data, dims);
    const result = (await session.run({ [input]: tensor }))[output];
    const values = Float32Array.from(result.data as Float32Array);
    tensor.dispose();
    result.dispose();
    return values;
  };
}
