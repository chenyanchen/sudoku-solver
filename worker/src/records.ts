// Record of public recognitions: the site's solve rate and new training data.
// Each upload is a reading. Stats count distinct images (by content hash) by
// their latest outcome: the latest reading, or a rescore if newer. A rescore
// reads every upload again with the deployed release (backend/rescore.py), so
// the rate is what that version solves. A reading counts as solved when its
// givens have a solution and the uploader did not correct them; a rescore when
// its givens have one.
// Keeps zero personal data: no IP addresses and no original file names.

import type { Grid } from '../../recognizer/src/solver.ts';

export const MIN_PUZZLE_GIVENS = 17;

export interface D1StatementLike {
  bind(...values: unknown[]): D1StatementLike;
  first<T = Record<string, unknown>>(): Promise<T | null>;
  run(): Promise<{ success?: boolean; meta?: Record<string, unknown> }>;
}

export interface D1Like {
  prepare(query: string): D1StatementLike;
}

export interface R2Like {
  head(key: string): Promise<{ size: number } | null>;
  put(key: string, value: ArrayBuffer | Uint8Array, options?: { httpMetadata?: { contentType?: string } }): Promise<unknown>;
  get(key: string): Promise<{ body: ReadableStream } | null>;
  list(options: { prefix: string; cursor?: string }): Promise<{ objects: { key: string }[]; truncated: boolean; cursor?: string }>;
}

export interface ReadingInput {
  image: Uint8Array;
  width: number | null;
  height: number | null;
  detector: string | null;
  status: 'unique' | 'ambiguous' | 'unsolvable' | null;
  grid: Grid | null;
  latencyMs: number;
  ocrModel: string | null;
}

export interface RescoreInput {
  imageSha256: string;
  version: string;
  detector: string | null;
  status: 'unique' | 'ambiguous' | 'unsolvable' | null;
  grid: Grid | null;
  latencyMs: number;
  ocrModel: string | null;
}

export interface SolveStats {
  solved: number;
  total: number;
  percentage: number;
}

/** Detect image extension and MIME type from magic bytes */
export function detectImageType(data: Uint8Array): { ext: string; mime: string } {
  if (data.length >= 12 && data[0] === 0x52 && data[1] === 0x49 && data[2] === 0x46 && data[3] === 0x46
      && data[8] === 0x57 && data[9] === 0x45 && data[10] === 0x42 && data[11] === 0x50) {
    return { ext: '.webp', mime: 'image/webp' };
  }
  if (data.length >= 3 && data[0] === 0xff && data[1] === 0xd8 && data[2] === 0xff) {
    return { ext: '.jpg', mime: 'image/jpeg' };
  }
  if (data.length >= 4 && data[0] === 0x89 && data[1] === 0x50 && data[2] === 0x4e && data[3] === 0x47) {
    return { ext: '.png', mime: 'image/png' };
  }
  if (data.length >= 4 && data[0] === 0x47 && data[1] === 0x49 && data[2] === 0x46 && data[3] === 0x38) {
    return { ext: '.gif', mime: 'image/gif' };
  }
  if (data.length >= 2 && data[0] === 0x42 && data[1] === 0x4d) {
    return { ext: '.bmp', mime: 'image/bmp' };
  }
  return { ext: '.img', mime: 'application/octet-stream' };
}

export async function sha256Hex(data: Uint8Array): Promise<string> {
  const copy = new Uint8Array(data.byteLength);
  copy.set(data);
  const digest = await crypto.subtle.digest('SHA-256', copy.buffer);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

function randomToken(): string {
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  let binary = '';
  for (const b of bytes) binary += String.fromCharCode(b);
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function nowIso(): string {
  return new Date().toISOString().replace(/\.\d{3}Z$/, '+00:00');
}

export async function addReading(
  db: D1Like,
  bucket: R2Like | undefined,
  input: ReadingInput,
): Promise<{ token: string; imageSha256: string; imageKept: boolean }> {
  const sha = await sha256Hex(input.image);
  const token = randomToken();
  const { ext, mime } = detectImageType(input.image);

  let kept = false;
  if (bucket && input.image.byteLength > 0) {
    const key = `uploads/${sha}${ext}`;
    const existing = await bucket.head(key);
    if (!existing) {
      await bucket.put(key, input.image, { httpMetadata: { contentType: mime } });
    }
    kept = true;
  }

  await db
    .prepare(
      'INSERT INTO readings (token, created_at, image_sha256, image_bytes, width, height, detector,'
      + ' status, grid, latency_ms, ocr_model, image_kept) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
    )
    .bind(
      token,
      nowIso(),
      sha,
      input.image.byteLength,
      input.width,
      input.height,
      input.detector,
      input.status,
      input.grid ? JSON.stringify(input.grid) : null,
      input.latencyMs,
      input.ocrModel,
      kept ? 1 : 0,
    )
    .run();

  return { token, imageSha256: sha, imageKept: kept };
}

export async function addCorrection(db: D1Like, token: string, grid: Grid): Promise<boolean> {
  const row = await db.prepare('SELECT id FROM readings WHERE token = ?').bind(token).first<{ id: number }>();
  if (!row) return false;
  await db
    .prepare('INSERT INTO corrections (reading_id, created_at, grid) VALUES (?, ?, ?)')
    .bind(row.id, nowIso(), JSON.stringify(grid))
    .run();
  return true;
}

export async function addRescore(db: D1Like, input: RescoreInput): Promise<boolean> {
  const row = await db
    .prepare('SELECT MAX(id) AS id FROM readings WHERE image_sha256 = ?')
    .bind(input.imageSha256)
    .first<{ id: number | null }>();
  if (!row || row.id == null) return false;
  await db
    .prepare(
      'INSERT INTO rescores (image_sha256, reading_id, created_at, version, detector, status,'
      + ' grid, latency_ms, ocr_model) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
    )
    .bind(
      input.imageSha256,
      row.id,
      nowIso(),
      input.version,
      input.detector,
      input.status,
      input.grid ? JSON.stringify(input.grid) : null,
      input.latencyMs,
      input.ocrModel,
    )
    .run();
  return true;
}

function solvesExpr(alias: string): string {
  return `(${alias}.status = 'unique' OR (${alias}.status = 'ambiguous' AND (`
    + `SELECT COUNT(*) FROM json_each(${alias}.grid) AS row, json_each(row.value) AS cell `
    + `WHERE cell.value != 0) >= ${MIN_PUZZLE_GIVENS}))`;
}

/** Images whose latest outcome solved. An ambiguous reading counts when it has
 * a puzzle's worth of givens: some published puzzles are ambiguous, but a
 * partial grid, or no Sudoku at all, has solutions too. */
export async function getStats(db: D1Like): Promise<SolveStats> {
  const row = await db
    .prepare(
      `SELECT COUNT(*) AS total, COALESCE(SUM(CASE
          WHEN s.reading_id >= r.id THEN ${solvesExpr('s')}
          ELSE ${solvesExpr('r')} AND NOT EXISTS (
              SELECT 1 FROM corrections c WHERE c.reading_id = r.id AND c.grid != r.grid
          )
      END), 0) AS solved
      FROM readings r
      LEFT JOIN rescores s
          ON s.id = (SELECT MAX(id) FROM rescores WHERE image_sha256 = r.image_sha256)
      WHERE r.id IN (SELECT MAX(id) FROM readings GROUP BY image_sha256)`,
    )
    .first<{ total: number; solved: number }>();

  const total = Number(row?.total ?? 0);
  const solved = Number(row?.solved ?? 0);
  const percentage = total ? Math.round((1000 * solved) / total) / 10 : 0.0;
  return { solved, total, percentage };
}
