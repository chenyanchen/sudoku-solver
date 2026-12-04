import { opencv, type Mat } from './cv.ts';

const MAX_PIXELS = 16_000_000; // iOS canvases hold 16,777,216

/** An image file as OpenCV decodes it: upright, BGR, stored colors unconverted. */
export async function decodeImage(file: Blob): Promise<Mat> {
  const options: ImageBitmapOptions = { colorSpaceConversion: 'none', premultiplyAlpha: 'none' };
  let bitmap = await createImageBitmap(file, options);
  const scale = Math.sqrt(MAX_PIXELS / (bitmap.width * bitmap.height));
  if (scale < 1) {
    const resizeWidth = Math.floor(bitmap.width * scale);
    const resizeHeight = Math.floor(bitmap.height * scale);
    bitmap.close();
    bitmap = await createImageBitmap(file, { ...options, resizeWidth, resizeHeight, resizeQuality: 'high' });
  }
  const { width, height } = bitmap;
  const context = new OffscreenCanvas(width, height).getContext('2d', { willReadFrequently: true })!;
  context.drawImage(bitmap, 0, 0);
  bitmap.close();
  const cv = opencv();
  const rgba = new cv.Mat(height, width, cv.CV_8UC4);
  const bgr = new cv.Mat();
  try {
    rgba.data.set(context.getImageData(0, 0, width, height).data);
    cv.cvtColor(rgba, bgr, cv.COLOR_RGBA2BGR);
    return bgr;
  } catch (error) {
    bgr.delete();
    throw error;
  } finally {
    rgba.delete();
  }
}
