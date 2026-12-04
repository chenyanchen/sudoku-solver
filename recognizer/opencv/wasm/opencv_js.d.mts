import type { CV } from '../../src/cv.ts';

declare const load: (options?: { locateFile?: (path: string) => string }) => Promise<CV>;
export default load;
