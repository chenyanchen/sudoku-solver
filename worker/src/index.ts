// Cloudflare Worker API for Sudoku Solver (browser-recognition architecture).
// Stores readings/corrections/rescores in D1 and deduplicated upload images in R2.

import { conflicts, isGrid, solve, solveUnique, undeterminedCells, type Grid } from '../../recognizer/src/solver.ts';
import {
  addCorrection,
  addReading,
  addRescore,
  clearStatsCache,
  detectImageType,
  getStats,
  removeArchived,
  type D1Like,
  type R2Like,
} from './records.ts';

export interface Env {
  DB: D1Like;
  BUCKET?: R2Like;
  ALLOWED_ORIGINS?: string;
  MAX_UPLOAD_BYTES?: string;
  MAX_DAILY_KEPT_BYTES?: string;
  MAX_KEPT_BYTES?: string;
  ADMIN_TOKEN?: string;
}

const VALID_STATUSES = new Set(['unique', 'ambiguous', 'unsolvable']);
const VALID_DETECTORS = new Set(['grid_cnn', 'corner_cnn', 'opencv']); // the last two from pages loaded before a deploy

function corsHeaders(request: Request, env: Env): Record<string, string> {
  const origin = request.headers.get('Origin');
  const allowed = (env.ALLOWED_ORIGINS ?? '*')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);
  let allowOrigin = '*';
  if (!allowed.includes('*')) {
    allowOrigin = origin && allowed.includes(origin) ? origin : allowed[0] ?? '';
  }
  const headers: Record<string, string> = {
    'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type, Authorization',
    'Access-Control-Max-Age': '86400',
  };
  if (allowOrigin) {
    headers['Access-Control-Allow-Origin'] = allowOrigin;
    if (allowOrigin !== '*') headers['Vary'] = 'Origin';
  }
  return headers;
}

function json(data: unknown, status: number, cors: Record<string, string>): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json; charset=utf-8', ...cors },
  });
}

function handleSolve(body: unknown, cors: Record<string, string>): Response {
  const grid = (body as { grid?: { cells?: unknown } } | null)?.grid?.cells;
  if (!isGrid(grid)) return json({ detail: 'Not a 9x9 or 16x16 grid.' }, 422, cors);
  const repeated = conflicts(grid);
  if (repeated.length) {
    return json(
      {
        success: false,
        original: grid,
        solved: null,
        message: 'Givens repeat in a row, column or box',
        status: 'unsolvable',
        conflicts: repeated,
      },
      200,
      cors,
    );
  }
  const { solution: unique, count } = solveUnique(grid);
  const solved = unique ?? solve(grid);
  if (!solved) {
    return json(
      { success: false, original: grid, solved: null, message: 'Puzzle has no solution', status: 'unsolvable', conflicts: [] },
      200,
      cors,
    );
  }
  const undetermined = count > 1 ? undeterminedCells(grid, solved) : [];
  if (undetermined === null || undetermined.length > 0) {
    return json(
      {
        success: true,
        original: grid,
        solved,
        message: 'Puzzle has several solutions',
        status: 'ambiguous',
        undetermined,
      },
      200,
      cors,
    );
  }
  return json(
    { success: true, original: grid, solved, message: 'Puzzle solved successfully', status: 'unique' },
    200,
    cors,
  );
}

async function handleCreateReading(request: Request, env: Env, cors: Record<string, string>): Promise<Response> {
  const maxBytes = Number(env.MAX_UPLOAD_BYTES ?? 10 * 1024 * 1024);
  let form: FormData;
  try {
    form = await request.formData();
  } catch {
    return json({ detail: 'Expected multipart/form-data' }, 400, cors);
  }

  const imageEntry = form.get('image');
  if (!imageEntry || typeof imageEntry === 'string') {
    return json({ detail: 'Missing image file' }, 400, cors);
  }
  if (imageEntry.size > maxBytes) {
    return json({ detail: `Image larger than ${Math.floor(maxBytes / 1024 / 1024)} MB.` }, 413, cors);
  }
  const bytes = new Uint8Array(await imageEntry.arrayBuffer());
  if (bytes.byteLength > maxBytes) {
    return json({ detail: `Image larger than ${Math.floor(maxBytes / 1024 / 1024)} MB.` }, 413, cors);
  }
  if (detectImageType(bytes).ext === '.img') {
    return json({ detail: 'Unsupported image format' }, 415, cors);
  }

  const rawMeta = form.get('metadata');
  let meta: Record<string, unknown> = {};
  if (typeof rawMeta === 'string' && rawMeta.trim()) {
    try {
      const parsed = JSON.parse(rawMeta);
      if (parsed && typeof parsed === 'object') meta = parsed as Record<string, unknown>;
    } catch {
      return json({ detail: 'Invalid metadata JSON' }, 400, cors);
    }
  }

  const status = meta.status == null ? null : String(meta.status);
  if (status !== null && !VALID_STATUSES.has(status)) {
    return json({ detail: 'Invalid status' }, 422, cors);
  }
  const detector = meta.detector == null ? null : String(meta.detector);
  if (detector !== null && !VALID_DETECTORS.has(detector)) {
    return json({ detail: 'Invalid detector' }, 422, cors);
  }
  let grid: Grid | null = null;
  if (meta.grid != null) {
    // Allow unsolvable grids (which may contain repeated digits misread) as long as shape & range match.
    if (!isShapeValidGrid(meta.grid)) {
      return json({ detail: 'Invalid grid shape' }, 422, cors);
    }
    grid = meta.grid;
  }

  const width = typeof meta.width === 'number' && Number.isFinite(meta.width) ? Math.round(meta.width) : null;
  const height = typeof meta.height === 'number' && Number.isFinite(meta.height) ? Math.round(meta.height) : null;
  const latencyMs = typeof meta.latency_ms === 'number' && Number.isFinite(meta.latency_ms) && meta.latency_ms >= 0
    ? meta.latency_ms
    : 0;
  const ocrModel = typeof meta.ocr_model === 'string' ? meta.ocr_model.slice(0, 64) : null;

  const budget = {
    dailyBytes: Number(env.MAX_DAILY_KEPT_BYTES ?? 200e6),
    totalBytes: Number(env.MAX_KEPT_BYTES ?? 3e9),
  };
  const saved = await addReading(env.DB, env.BUCKET, budget, {
    image: bytes,
    width,
    height,
    detector,
    status: status as 'unique' | 'ambiguous' | 'unsolvable' | null,
    grid,
    latencyMs,
    ocrModel,
  });
  return json({ stored: true, token: saved.token }, 200, cors);
}

function isShapeValidGrid(grid: unknown): grid is Grid {
  if (!Array.isArray(grid)) return false;
  const n = grid.length;
  if (n !== 9 && n !== 16) return false;
  return grid.every(
    (row) => Array.isArray(row) && row.length === n
      && row.every((c) => typeof c === 'number' && Number.isInteger(c) && c >= 0 && c <= n),
  );
}

async function handleFeedback(request: Request, env: Env, cors: Record<string, string>): Promise<Response> {
  let body: { token?: unknown; grid?: { cells?: unknown } };
  try {
    body = (await request.json()) as { token?: unknown; grid?: { cells?: unknown } };
  } catch {
    return json({ detail: 'Invalid JSON' }, 400, cors);
  }
  const token = typeof body?.token === 'string' ? body.token : '';
  const grid = body?.grid?.cells;
  // What the image shows counts: a player's mistake may repeat a digit.
  if (!token || !isGrid(grid)) {
    return json({ detail: 'Invalid Sudoku grid' }, 422, cors);
  }
  const stored = await addCorrection(env.DB, token, grid);
  if (!stored) return json({ detail: 'Unknown reading' }, 404, cors);
  return json({ stored: true }, 200, cors);
}

/** A refusal unless the request carries the admin token. */
function adminRefusal(request: Request, env: Env, cors: Record<string, string>): Response | null {
  if (!env.ADMIN_TOKEN) return json({ detail: 'Admin endpoint disabled' }, 503, cors);
  const auth = request.headers.get('Authorization') ?? '';
  if (auth !== `Bearer ${env.ADMIN_TOKEN}`) return json({ detail: 'Unauthorized' }, 401, cors);
  return null;
}

/** The uploads in R2: list their keys, read one, or delete one that the data
 * lake has (scripts/archive_uploads.py). */
async function handleAdminUploads(method: string, pathname: string, env: Env, cors: Record<string, string>): Promise<Response> {
  if (!env.BUCKET) return json({ detail: 'No bucket' }, 503, cors);
  const name = pathname.slice('/api/v1/admin/uploads'.length);
  if (!name && method === 'GET') {
    const keys: string[] = [];
    let cursor: string | undefined;
    do {
      const page = await env.BUCKET.list({ prefix: 'uploads/', cursor });
      keys.push(...page.objects.map((o) => o.key));
      cursor = page.truncated ? page.cursor : undefined;
    } while (cursor);
    return json({ keys }, 200, cors);
  }
  if (!/^\/[0-9a-f]{64}\.[a-z]+$/.test(name)) return json({ detail: 'Not found' }, 404, cors);
  if (method === 'DELETE') {
    await removeArchived(env.DB, env.BUCKET, `uploads${name}`);
    return json({ deleted: true }, 200, cors);
  }
  const object = await env.BUCKET.get(`uploads${name}`);
  if (!object) return json({ detail: 'Not found' }, 404, cors);
  return new Response(object.body, { headers: { 'Content-Type': 'application/octet-stream', ...cors } });
}

async function handleAdminRescores(request: Request, env: Env, cors: Record<string, string>): Promise<Response> {

  let body: { version?: unknown; items?: unknown };
  try {
    body = (await request.json()) as { version?: unknown; items?: unknown };
  } catch {
    return json({ detail: 'Invalid JSON' }, 400, cors);
  }
  if (typeof body.version !== 'string' || !body.version || !Array.isArray(body.items)) {
    return json({ detail: 'Expected {version, items}' }, 422, cors);
  }

  let stored = 0;
  for (const raw of body.items as Record<string, unknown>[]) {
    const sha = typeof raw?.image_sha256 === 'string' ? raw.image_sha256 : '';
    const status = raw?.status == null ? null : String(raw.status);
    if (!sha || (status !== null && !VALID_STATUSES.has(status))) continue;
    const ok = await addRescore(env.DB, {
      imageSha256: sha,
      version: body.version,
      detector: raw.detector == null ? null : String(raw.detector),
      status: status as 'unique' | 'ambiguous' | 'unsolvable' | null,
      grid: isShapeValidGrid(raw.grid) ? raw.grid : null,
      latencyMs: typeof raw.latency_ms === 'number' ? raw.latency_ms : 0,
      ocrModel: typeof raw.ocr_model === 'string' ? raw.ocr_model : null,
    });
    if (ok) stored++;
  }
  await clearStatsCache(env.DB);
  return json({ stored, total: body.items.length }, 200, cors);
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const cors = corsHeaders(request, env);
    if (request.method === 'OPTIONS') {
      return new Response(null, { status: 204, headers: cors });
    }

    const { pathname } = new URL(request.url);
    if (request.method === 'GET' && pathname === '/health') {
      return json({ status: 'healthy', runtime: 'cloudflare-worker' }, 200, cors);
    }
    if (request.method === 'GET' && pathname === '/api/v1/stats') {
      return json(await getStats(env.DB), 200, cors);
    }
    if (request.method === 'POST' && pathname === '/api/v1/sudoku:solve') {
      try {
        return handleSolve(await request.json(), cors);
      } catch {
        return json({ detail: 'Invalid JSON' }, 400, cors);
      }
    }
    if (request.method === 'POST' && pathname === '/api/v1/readings') {
      return handleCreateReading(request, env, cors);
    }
    if (request.method === 'POST' && pathname === '/api/v1/sudoku:feedback') {
      return handleFeedback(request, env, cors);
    }
    if (pathname.startsWith('/api/v1/admin/')) {
      const refusal = adminRefusal(request, env, cors);
      if (refusal) return refusal;
      if (request.method === 'POST' && pathname === '/api/v1/admin/rescores') {
        return handleAdminRescores(request, env, cors);
      }
      if ((request.method === 'GET' || request.method === 'DELETE') && pathname.startsWith('/api/v1/admin/uploads')) {
        return handleAdminUploads(request.method, pathname, env, cors);
      }
    }

    return json({ detail: 'Not found' }, 404, cors);
  },
};
