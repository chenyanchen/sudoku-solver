// Port of the line and lattice fitting in backend/cv/grid_detector.py.

import {
  countPerColumn, countPerRow, morph, ones, opencv, perspective, scoped, toGray, inverted, warpGrid,
  type Mat, type Point, type Quad, type Scope,
} from './cv.ts';
import { cross, rint, searchSorted, sum, type Vec3 } from './numeric.ts';

const LINE_TOL = 0.25; // cells
const SNAP_PX = 30; // canvas pixels per cell

type Line = [first: number, last: number];

interface Phase {
  position: number;
  period: number;
  pinned: boolean;
}

/** Whether a warped grid is a size x size lattice spanning the image: both
 * directions miss at most 2 lines, or one misses at most 1. Lines may be dark
 * on light or light on dark; 16x16 lines are looked for at low contrast too. */
export function hasRegularGridLines(gray: Mat, size = 9): boolean {
  const lines = size + 1;
  return scoped((s) => {
    const negative = inverted(s, gray);
    for (const faint of size > 9 ? [false, true] : [false]) {
      for (const image of [gray, negative]) {
        const [rows, cols] = detectGridLines(image, faint);
        const h = latticeHits(rows, gray.rows, lines);
        const v = latticeHits(cols, gray.cols, lines);
        if (Math.min(h, v) >= lines - 2 || Math.max(h, v) >= lines - 1) return true;
      }
    }
    return false;
  });
}

export function warpHasRegularLines(warped: Mat, size = 9): boolean {
  return scoped((s) => hasRegularGridLines(toGray(s, warped), size));
}

function detectGridLines(gray: Mat, faint: boolean): [rows: number[], cols: number[]] {
  return scoped((s) => {
    let binary = lineMask(s, gray, faint);
    if (faint) {
      const joined = s.mat();
      opencv().bitwise_or(
        morph(s, binary, 'close', ones(s, 1, 10)), morph(s, binary, 'close', ones(s, 10, 1)), joined,
      );
      binary = joined;
    }
    const hLines = morph(s, binary, 'open', ones(s, 1, Math.floor(gray.cols / 5)));
    const vLines = morph(s, binary, 'open', ones(s, Math.floor(gray.rows / 5), 1));
    return [linePeaks(countPerRow(hLines)), linePeaks(countPerColumn(vLines))];
  });
}

/** Dark pixels against the local mean; `faint` lowers the contrast needed. */
function lineMask(s: Scope, gray: Mat, faint: boolean): Mat {
  const cv = opencv();
  const out = s.mat();
  cv.adaptiveThreshold(gray, out, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY_INV, 15, faint ? 3 : 10);
  return out;
}

/** Centres of the runs above 30% of the projection's maximum. */
function linePeaks(projection: Float64Array): number[] {
  const max = projection.reduce((a, b) => Math.max(a, b), 0);
  if (max === 0) return [];
  const threshold = max * 255 * 0.3;
  return runs(projection.length, (i) => projection[i] * 255 > threshold).map(([a, b]) => Math.floor((a + b) / 2));
}

/** [first, last] index of each run where `above` holds. */
function runs(length: number, above: (i: number) => boolean): [number, number][] {
  const out: [number, number][] = [];
  let start = -1;
  for (let i = 0; i <= length; i++) {
    const on = i < length && above(i);
    if (on && start < 0) start = i;
    if (!on && start >= 0) {
      out.push([start, i - 1]);
      start = -1;
    }
  }
  return out;
}

/** How many of `lines` equally spaced lines from edge to edge have a peak nearby. */
function latticeHits(peaks: number[], size: number, lines: number): number {
  const step = (size - 1) / (lines - 1);
  let hits = 0;
  for (let k = 0; k < lines; k++) if (peaks.some((p) => Math.abs(p - k * step) < LINE_TOL * step)) hits++;
  return hits;
}

/** The corners of the size x size grid around a quad assumed to span `cells` x
 * `cells` cells, or null. See snap_to_lattice in grid_detector.py. */
export function snapToLattice(image: Mat, corners: Quad, cells: number, size = 9): Quad | null {
  let margin = 1.5;
  let box = 0;
  let quad = corners;
  if (cells < size) {
    const own = fitLattice(image, quad, cells, 0.5, cells + 1);
    if (!own) return null;
    quad = own;
    margin = size - cells + 1;
    box = Math.round(Math.sqrt(size));
  }
  const found = fitLattice(image, quad, cells, margin, size + 1, box);
  if (!found) return null;
  // Lines measured across one box give the grid's tilt three times magnified;
  // measured across the whole grid, as found, they do not.
  const snapped = (box && fitLattice(image, found, size, 1.5, size + 1, size, true)) || found;
  return scoped((s) => (warpHasRegularLines(s.own(warpGrid(image, snapped)), size) ? snapped : null));
}

function fitLattice(
  image: Mat, corners: Quad, cells: number, margin: number, lines: number, box = 0, pinned = false,
): Quad | null {
  const cv = opencv();
  const px = SNAP_PX;
  const size = rint((cells + 2 * margin) * px);
  return scoped((s) => {
    const cellToImage = perspective(s, [[0, 0], [cells, 0], [cells, cells], [0, cells]], corners).data64F;
    // cellToImage @ [[1/px, 0, -margin], [0, 1/px, -margin], [0, 0, 1]], the latter in float32
    const k = Math.fround(1 / px);
    const m = new Float64Array(9);
    for (let r = 0; r < 3; r++) {
      const [a, b, c] = [cellToImage[3 * r], cellToImage[3 * r + 1], cellToImage[3 * r + 2]];
      m[3 * r] = a * k;
      m[3 * r + 1] = b * k;
      m[3 * r + 2] = a * -margin + b * -margin + c;
    }
    const canvasToImage = s.own(cv.matFromArray(3, 3, cv.CV_64FC1, Array.from(m)));
    const canvasSize = new cv.Size(size, size);
    const canvas = s.mat();
    cv.warpPerspective(image, canvas, canvasToImage, canvasSize, cv.WARP_INVERSE_MAP | cv.INTER_AREA);
    const gray = toGray(s, canvas);
    // The canvas reaches past the image when a screenshot crops the grid.
    // Lines there cannot be seen, so they do not count as missing; the image's
    // own edge, a few pixels in, is no evidence of a line either.
    const white = s.own(new cv.Mat(image.rows, image.cols, cv.CV_8UC1, new cv.Scalar(255)));
    const covered = s.mat();
    cv.warpPerspective(white, covered, canvasToImage, canvasSize, cv.WARP_INVERSE_MAP | cv.INTER_NEAREST);
    const inside = morph(s, covered, 'erode', ones(s, 7, 7));
    const [a, b, c] = [0.1, 0.5, 0.9].map((f) => rint((margin + cells * f) * px));
    const strips: [number, number][] = [[a, b], [b, c]];
    const centres: [number, number] = [(a + b) / 2, (b + c) / 2];
    const minHits = lines > 4 ? lines - 2 : lines;
    const prior: Line | null = lines === cells + 1 ? [margin * px, (margin + cells) * px] : null;
    const phase: Phase | null = box ? { position: margin * px, period: box, pinned } : null;
    const seenRows = strips.map(([lo, hi]) => countPerRow(inside, lo, hi).map((n) => (n / (hi - lo) > 0.5 ? 1 : 0)));
    const seenCols = strips.map(([lo, hi]) => countPerColumn(inside, lo, hi).map((n) => (n / (hi - lo) > 0.5 ? 1 : 0)));

    // Lines may be dark on light, or light gaps between darker tiles; faint
    // ones (tried last) are blurred into dashes, which are joined.
    for (const variant of ['dark', 'light', 'faint']) {
      const low = variant === 'faint';
      const binary = lineMask(s, variant === 'light' ? inverted(s, gray) : gray, low);
      let hMask = binary;
      let vMask = binary;
      let run = px; // a line must be this long, unbroken, in one canvas row/column
      if (low) {
        hMask = morph(s, binary, 'close', ones(s, 1, px / 3));
        vMask = morph(s, binary, 'close', ones(s, px / 3, 1));
        run = px / 2;
      }
      const hLines = morph(s, hMask, 'open', ones(s, 1, run));
      const vLines = morph(s, vMask, 'open', ones(s, run, 1));
      const rows: (Line | null)[] = [];
      const cols: (Line | null)[] = [];
      strips.forEach(([lo, hi], i) => {
        const rowPeaks = coveragePeaks(countPerRow(hLines, lo, hi), hi - lo, seenRows[i]);
        rows.push(fitLines(rowPeaks, px, lines, minHits, prior, seenRows[i], phase));
        const colPeaks = coveragePeaks(countPerColumn(vLines, lo, hi), hi - lo, seenCols[i]);
        cols.push(fitLines(colPeaks, px, lines, minHits, prior, seenCols[i], phase));
      });
      const [r0, r1, c0, c1] = [rows[0], rows[1], cols[0], cols[1]];
      if (!r0 || !r1 || !c0 || !c1) continue;
      // Both strips must have found the same lines, not lattices a line apart.
      const apart = (p: Line, q: Line) => Math.max(Math.abs(p[0] - q[0]), Math.abs(p[1] - q[1])) > px / 2;
      if (apart(r0, r1) || apart(c0, c1)) continue;
      return latticeCorners([r0, r1], [c0, c1], centres, m);
    }
    return null;
  });
}

/** The fitted lattice's corners in the image. */
function latticeCorners(rows: [Line, Line], cols: [Line, Line], centres: [number, number], m: Float64Array): Quad {
  const hLine = (k: number): Vec3 => cross([centres[0], rows[0][k], 1], [centres[1], rows[1][k], 1]);
  const vLine = (k: number): Vec3 => cross([cols[0][k], centres[0], 1], [cols[1][k], centres[1], 1]);
  return [[0, 0], [1, 0], [1, 1], [0, 1]].map(([x, y]): Point => {
    const p = cross(vLine(x), hLine(y));
    const px = Math.fround(p[0] / p[2]);
    const py = Math.fround(p[1] / p[2]);
    const w = m[6] * px + m[7] * py + m[8];
    const inv = Math.abs(w) > 2 ** -23 ? 1 / w : 0;
    return [
      Math.fround((px * m[0] + py * m[1] + m[2]) * inv), Math.fround((px * m[3] + py * m[4] + m[5]) * inv),
    ];
  }) as Quad;
}

/** Centres of the runs where more than half the strip is covered and seen. */
function coveragePeaks(counts: Float64Array, width: number, seen: Float64Array): number[] {
  return runs(counts.length, (i) => seen[i] > 0 && (counts[i] * 255) / width / 255 > 0.5).map(([a, b]) => (a + b) / 2);
}

interface Proposal {
  start: number;
  end: number;
  slope: number;
  hits: number;
  misses: number;
  shift: number;
  residual: number;
}

/** (first, last) of `count` equally spaced lines (spacing ±25%) fitted to the
 * ascending `peaks`; see _fit_lines in grid_detector.py for what wins. */
export function fitLines(
  peaks: number[], spacing: number, count: number, minHits: number,
  prior: Line | null, seen: ArrayLike<number> | null, phase: Phase | null,
): Line | null {
  if (peaks.length > 3 * count) return null; // texture, not lines
  const proposals: Proposal[] = [];
  const lines = new Float64Array(count);
  const matched = new Float64Array(count);
  const w = new Float64Array(count);
  const term = new Float64Array(count);
  const total = (f: (k: number) => number): number => {
    for (let k = 0; k < count; k++) term[k] = f(k);
    return sum(term);
  };
  for (let i = 0; i < peaks.length; i++) {
    for (let j = i + 1; j < peaks.length; j++) {
      const gaps = rint((peaks[j] - peaks[i]) / spacing);
      if (gaps < 1 || gaps >= count) continue;
      const step = (peaks[j] - peaks[i]) / gaps;
      if (Math.abs(step - spacing) > 0.25 * spacing) continue;
      for (let first = 0; first < count - gaps; first++) {
        let hits = 0;
        let unseen = 0;
        for (let k = 0; k < count; k++) {
          const line = peaks[i] + (k - first) * step;
          lines[k] = line;
          // The peak nearest the line (the lower one of two as near).
          const right = Math.min(Math.max(searchSorted(peaks, line), 1), peaks.length - 1);
          const dLeft = Math.abs(peaks[right - 1] - line);
          const dRight = Math.abs(peaks[right] - line);
          matched[k] = peaks[dRight < dLeft ? right : right - 1];
          w[k] = Math.min(dLeft, dRight) < 0.15 * step ? 1 : 0;
          hits += w[k];
          if (seen && !w[k]) {
            const at = rint(line);
            if (at < 0 || at >= seen.length || !seen[at]) unseen++;
          }
        }
        if (hits < minHits) continue;
        // Least-squares line through (line index, matched peak) over the hits.
        const meanX = total((k) => w[k] * k) / hits;
        const meanY = total((k) => w[k] * matched[k]) / hits;
        const slope = total((k) => (k - meanX) * w[k] * (matched[k] - meanY))
          / total((k) => ((k - meanX) * w[k]) * ((k - meanX) * w[k]));
        const start = meanY - slope * meanX;
        const residual = total((k) => Math.abs(start + slope * k - matched[k]) * w[k]) / hits;
        const end = start + (count - 1) * slope;
        const shift = prior ? rint(Math.abs(start - prior[0] + end - prior[1]) / 2 / slope) : 0;
        proposals.push({ start, end, slope, hits, misses: count - hits - unseen, shift, residual });
      }
    }
  }
  if (!proposals.length) return null;
  // Best first: fewest misses, then least shift, most hits, least residual.
  proposals.sort((p, q) => p.misses - q.misses || p.shift - q.shift || q.hits - p.hits || p.residual - q.residual);
  const best = proposals[0];
  if (!phase) return [best.start, best.end];
  const aligned = proposals.find((p) => {
    const at = (phase.position - p.start) / p.slope;
    return Math.abs(at - phase.period * rint(at / phase.period)) <= 0.3;
  });
  // Unless pinned, alignment only breaks ties: an aligned lattice matching
  // fewer lines than the best one means the quad is no box of this grid.
  if (!aligned || (!phase.pinned && aligned.hits < best.hits)) return null;
  return [aligned.start, aligned.end];
}
