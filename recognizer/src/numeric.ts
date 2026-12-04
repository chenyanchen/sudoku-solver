// numpy semantics the readings depend on.

/** Round half to even (np.rint, Python's round). */
export function rint(x: number): number {
  const floor = Math.floor(x);
  const diff = x - floor;
  if (diff < 0.5) return floor;
  if (diff > 0.5) return floor + 1;
  return floor % 2 === 0 ? floor : floor + 1;
}

/** np.sum of up to 128 values: eight running sums, which is how ties between
 * equally good lattices come out the same as in Python. */
export function sum(a: ArrayLike<number>): number {
  const n = a.length;
  let i = 0;
  let total = 0;
  if (n >= 8) {
    const r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
    for (i = 8; i < n - (n % 8); i += 8) for (let k = 0; k < 8; k++) r[k] += a[i + k];
    total = r[0] + r[1] + (r[2] + r[3]) + (r[4] + r[5] + (r[6] + r[7]));
  }
  for (; i < n; i++) total += a[i];
  return total;
}

/** First index whose value is >= x in an ascending array (np.searchsorted). */
export function searchSorted(a: ArrayLike<number>, x: number): number {
  let lo = 0;
  let hi = a.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (a[mid] < x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

export type Vec3 = [number, number, number];

export function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
