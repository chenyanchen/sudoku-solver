// Record of public recognitions: the site's solve rate and new training data.
// Each upload is a reading. Stats count distinct images (by content hash) by
// their latest outcome: the latest reading, or a rescore if newer. A rescore
// reads every upload again with the deployed release (backend/rescore.py), so
// the rate is what that version solves. A reading counts as solved when its
// givens have a solution and the uploader did not correct them; a rescore when
// its givens have one.
// Keeps zero personal data: no IP addresses and no original file names.

import type { Grid, Rules } from '../../recognizer/src/solver.ts';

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
  put(key: string, value: ArrayBuffer | Uint8Array, options?: { httpMetadata?: { contentType?: string } }): Promise<unknown>;
  get(key: string): Promise<{ body: ReadableStream } | null>;
  delete(key: string): Promise<void>;
  list(options: { prefix: string; cursor?: string }): Promise<{ objects: { key: string }[]; truncated: boolean; cursor?: string }>;
}

/** How many bytes of new images R2 takes: a day, and in all. The endpoint is
 * public and R2 has no spending limit, so this is what keeps it in the free tier. */
export interface UploadBudget {
  dailyBytes: number;
  totalBytes: number;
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

// readings.image_kept: where the image is.
const NOT_KEPT = 0;
const IN_R2 = 1;
const ARCHIVED = 2; // moved to the data lake (scripts/archive_uploads.py)

/** Bytes of the distinct images whose readings match. */
const imageBytes = (where: string): string =>
  `(SELECT COALESCE(SUM(bytes), 0) FROM (SELECT MAX(image_bytes) AS bytes FROM readings WHERE ${where} GROUP BY image_sha256))`;

/** Record a reading and keep its image, unless the image is over the budget:
 * the reading is then recorded without it (NOT_KEPT). */
export async function addReading(
  db: D1Like,
  bucket: R2Like | undefined,
  budget: UploadBudget,
  input: ReadingInput,
): Promise<{ token: string; imageSha256: string; imageKept: boolean }> {
  const sha = await sha256Hex(input.image);
  const token = randomToken();
  const now = nowIso();
  const bytes = input.image.byteLength;

  const known = await db
    .prepare('SELECT MAX(image_kept) AS kept FROM readings WHERE image_sha256 = ?')
    .bind(sha)
    .first<{ kept: number | null }>();
  const isNew = !known?.kept && bucket !== undefined && bytes > 0;
  // One statement checks the budget and claims the bytes, so concurrent uploads cannot overrun it.
  const row = await db
    .prepare(
      'INSERT INTO readings (token, created_at, image_sha256, image_bytes, width, height, detector,'
      + ' status, grid, latency_ms, ocr_model, image_kept) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11,'
      + ` CASE WHEN ?12 THEN ${imageBytes(`image_kept > ${NOT_KEPT} AND created_at >= ?13`)} + ?4 <= ?14`
      + ` AND ${imageBytes(`image_kept = ${IN_R2}`)} + ?4 <= ?15 ELSE ?16 END)`
      + ' RETURNING image_kept',
    )
    .bind(
      token,
      now,
      sha,
      bytes,
      input.width,
      input.height,
      input.detector,
      input.status,
      input.grid ? JSON.stringify(input.grid) : null,
      input.latencyMs,
      input.ocrModel,
      isNew ? 1 : 0,
      now.slice(0, 10),
      budget.dailyBytes,
      budget.totalBytes,
      known?.kept ?? NOT_KEPT,
    )
    .first<{ image_kept: number }>();

  let kept = Boolean(row?.image_kept);
  if (kept && isNew) {
    const { ext, mime } = detectImageType(input.image);
    try {
      await bucket.put(`uploads/${sha}${ext}`, input.image, { httpMetadata: { contentType: mime } });
    } catch (error) {
      console.error('image not kept', error);
      kept = false;
      await db.prepare('UPDATE readings SET image_kept = ? WHERE token = ?').bind(NOT_KEPT, token).run();
    }
  }
  return { token, imageSha256: sha, imageKept: kept };
}

/** Remove an image from R2 that the data lake has. The record goes first: an
 * image left behind is still listed, and the next archive removes it. */
export async function removeArchived(db: D1Like, bucket: R2Like, key: string): Promise<void> {
  const sha = key.slice('uploads/'.length).split('.')[0];
  await db
    .prepare('UPDATE readings SET image_kept = ? WHERE image_sha256 = ? AND image_kept = ?')
    .bind(ARCHIVED, sha, IN_R2)
    .run();
  await bucket.delete(key);
}

/** `rules`: cages or regions, if the uploader changed them too. */
export async function addCorrection(db: D1Like, token: string, grid: Grid, rules: Rules | null = null): Promise<boolean> {
  const row = await db.prepare('SELECT id FROM readings WHERE token = ?').bind(token).first<{ id: number }>();
  if (!row) return false;
  await db
    .prepare('INSERT INTO corrections (reading_id, created_at, grid, rules) VALUES (?, ?, ?, ?)')
    .bind(row.id, nowIso(), JSON.stringify(grid), rules && JSON.stringify(rules))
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

/** The stats, counted at most once per STATS_TTL_S: a count reads every reading
 * and rescore, and D1's free tier allows 5 million rows a day. */
const STATS_TTL_S = 600;

export async function getStats(db: D1Like): Promise<SolveStats> {
  const now = Math.floor(Date.now() / 1000);
  const cached = await db
    .prepare('SELECT solved, total, percentage FROM stats_cache WHERE id = 1 AND counted_at > ?')
    .bind(now - STATS_TTL_S)
    .first<SolveStats>();
  if (cached) return { solved: cached.solved, total: cached.total, percentage: cached.percentage };
  const stats = await countStats(db);
  await db
    .prepare('INSERT OR REPLACE INTO stats_cache (id, counted_at, solved, total, percentage) VALUES (1, ?, ?, ?, ?)')
    .bind(now, stats.solved, stats.total, stats.percentage)
    .run();
  return stats;
}

export async function clearStatsCache(db: D1Like): Promise<void> {
  await db.prepare('DELETE FROM stats_cache').run();
}

/** Images whose latest outcome solved. An ambiguous reading counts when it has
 * a puzzle's worth of givens: some published puzzles are ambiguous, but a
 * partial grid, or no Sudoku at all, has solutions too. */
async function countStats(db: D1Like): Promise<SolveStats> {
  const row = await db
    .prepare(
      `SELECT COUNT(*) AS total, COALESCE(SUM(CASE
          WHEN s.reading_id >= r.id THEN ${solvesExpr('s')}
          ELSE ${solvesExpr('r')} AND NOT EXISTS (
              SELECT 1 FROM corrections c WHERE c.reading_id = r.id AND (c.grid != r.grid OR c.rules IS NOT NULL)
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
