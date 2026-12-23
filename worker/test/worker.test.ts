import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import test from 'node:test';
import worker, { type Env } from '../src/index.ts';
import type { D1Like, D1StatementLike, R2Like } from '../src/records.ts';

const SCHEMA = readFileSync(new URL('../schema.sql', import.meta.url), 'utf8');
const EMPTY_GRID = Array.from({ length: 9 }, () => Array(9).fill(0));
const JPG = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 1, 2, 3, 4]);
const PNG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 1, 2, 3, 4]);

function makeTestEnv(extra: Partial<Env> = {}): { env: Env; bucket: Map<string, Uint8Array>; db: DatabaseSync } {
  const db = new DatabaseSync(':memory:');
  db.exec(SCHEMA);

  const d1: D1Like = {
    prepare(query: string): D1StatementLike {
      let params: unknown[] = [];
      const stmt: D1StatementLike = {
        bind(...values: unknown[]) {
          params = values;
          return stmt;
        },
        async first<T>() {
          const row = db.prepare(query).get(...(params as never[])) as T | undefined;
          return row ?? null;
        },
        async run() {
          db.prepare(query).run(...(params as never[]));
          return { success: true };
        },
      };
      return stmt;
    },
  };

  const store = new Map<string, Uint8Array>();
  const r2: R2Like = {
    async head(key: string) {
      const data = store.get(key);
      return data ? { size: data.byteLength } : null;
    },
    async put(key: string, value: ArrayBuffer | Uint8Array) {
      store.set(key, value instanceof Uint8Array ? new Uint8Array(value) : new Uint8Array(value));
    },
    async get(key: string) {
      const data = store.get(key);
      return data ? { body: new Response(data.slice()).body! } : null;
    },
    async list({ prefix }: { prefix: string }) {
      return { objects: [...store.keys()].filter((k) => k.startsWith(prefix)).map((key) => ({ key })), truncated: false };
    },
  };

  return {
    env: {
      DB: d1,
      BUCKET: r2,
      ALLOWED_ORIGINS: 'https://sudokusolver.siliconseries.com',
      MAX_UPLOAD_BYTES: '1048576',
      ...extra,
    },
    bucket: store,
    db,
  };
}

function makeReadingRequest(bytes: Uint8Array, metadata: Record<string, unknown>, origin = 'https://sudokusolver.siliconseries.com'): Request {
  const form = new FormData();
  form.append('image', new Blob([bytes], { type: 'image/jpeg' }), 'puzzle.jpg');
  form.append('metadata', JSON.stringify(metadata));
  return new Request('https://api.test/api/v1/readings', {
    method: 'POST',
    headers: { Origin: origin },
    body: form,
  });
}

function gridWithGivens(count: number): number[][] {
  return Array.from({ length: 9 }, (_, r) =>
    Array.from({ length: 9 }, (_, c) => (r * 9 + c < count ? 1 : 0)),
  );
}

test('readings deduplicate images in R2 and stats count each image by its latest outcome', async () => {
  const { env, bucket } = makeTestEnv();

  // 1. Image A: unsolvable then unique -> counts as solved, stored once in R2.
  let resp = await worker.fetch(makeReadingRequest(JPG, { detector: 'opencv', status: 'unsolvable', grid: EMPTY_GRID, latency_ms: 42 }), env);
  assert.equal(resp.status, 200);
  resp = await worker.fetch(makeReadingRequest(JPG, { detector: 'opencv', status: 'unique', grid: EMPTY_GRID, latency_ms: 35, ocr_model: '20261123.1' }), env);
  assert.equal(resp.status, 200);
  const { token: tokenA } = (await resp.json()) as { token: string };
  assert.ok(tokenA);
  assert.equal(bucket.size, 1);
  assert.ok([...bucket.keys()][0].startsWith('uploads/') && [...bucket.keys()][0].endsWith('.jpg'));

  // 2. Image B: ambiguous with 17 givens -> counts as solved.
  await worker.fetch(makeReadingRequest(PNG, { detector: 'corner_cnn', status: 'ambiguous', grid: gridWithGivens(17), latency_ms: 80 }), env);

  // 3. Image C: ambiguous with 16 givens -> does NOT count as solved.
  const imgC = new Uint8Array([0xff, 0xd8, 0xff, 9, 9, 9]);
  await worker.fetch(makeReadingRequest(imgC, { detector: 'opencv', status: 'ambiguous', grid: gridWithGivens(16), latency_ms: 50 }), env);

  const stats1 = (await (await worker.fetch(new Request('https://api.test/api/v1/stats'), env)).json()) as {
    solved: number; total: number; percentage: number;
  };
  assert.deepEqual(stats1, { solved: 2, total: 3, percentage: 66.7 });

  // 4. Unchanged feedback keeps A solved; changed feedback marks A unsolved.
  let fb = await worker.fetch(new Request('https://api.test/api/v1/sudoku:feedback', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ token: tokenA, grid: { cells: EMPTY_GRID } }),
  }), env);
  assert.equal(fb.status, 200);
  assert.equal(((await (await worker.fetch(new Request('https://api.test/api/v1/stats'), env)).json()) as { solved: number }).solved, 2);

  const fixed = EMPTY_GRID.map((row) => row.slice());
  fixed[0][0] = 5;
  fb = await worker.fetch(new Request('https://api.test/api/v1/sudoku:feedback', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ token: tokenA, grid: { cells: fixed } }),
  }), env);
  assert.equal(fb.status, 200);
  assert.equal(((await (await worker.fetch(new Request('https://api.test/api/v1/stats'), env)).json()) as { solved: number }).solved, 1);

  // Unknown token returns 404.
  const missing = await worker.fetch(new Request('https://api.test/api/v1/sudoku:feedback', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ token: 'unknown', grid: { cells: fixed } }),
  }), env);
  assert.equal(missing.status, 404);
});

test('admin rescores require bearer token and override older readings in stats', async () => {
  const { env } = makeTestEnv({ ADMIN_TOKEN: 'secret-token' });
  await worker.fetch(makeReadingRequest(JPG, { detector: 'opencv', status: 'unsolvable', grid: EMPTY_GRID, latency_ms: 20 }), env);

  const denied = await worker.fetch(new Request('https://api.test/api/v1/admin/rescores', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ version: 'r2', items: [] }),
  }), env);
  assert.equal(denied.status, 401);

  const sha = [...new Uint8Array(await crypto.subtle.digest('SHA-256', JPG))].map((b) => b.toString(16).padStart(2, '0')).join('');
  const ok = await worker.fetch(new Request('https://api.test/api/v1/admin/rescores', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Authorization: 'Bearer secret-token' },
    body: JSON.stringify({
      version: 'r2',
      items: [{ image_sha256: sha, detector: 'opencv', status: 'unique', grid: EMPTY_GRID, latency_ms: 15, ocr_model: 'v2' }],
    }),
  }), env);
  assert.equal(ok.status, 200);
  const stats = (await (await worker.fetch(new Request('https://api.test/api/v1/stats'), env)).json()) as { solved: number; total: number };
  assert.deepEqual({ solved: stats.solved, total: stats.total }, { solved: 1, total: 1 });

  // The rescore reads the uploads through the same token.
  const admin = { headers: { Authorization: 'Bearer secret-token' } };
  assert.equal((await worker.fetch(new Request('https://api.test/api/v1/admin/uploads'), env)).status, 401);
  const { keys } = (await (await worker.fetch(new Request('https://api.test/api/v1/admin/uploads', admin), env)).json()) as { keys: string[] };
  assert.deepEqual(keys, [`uploads/${sha}.jpg`]);
  const image = await worker.fetch(new Request(`https://api.test/api/v1/admin/${keys[0]}`, admin), env);
  assert.deepEqual(new Uint8Array(await image.arrayBuffer()), JPG);
  assert.equal((await worker.fetch(new Request('https://api.test/api/v1/admin/uploads/../x', admin), env)).status, 404);
});

test('sudoku:solve endpoint validates, solves, and reports invalid/no_solution', async () => {
  const { env } = makeTestEnv();
  const clash = EMPTY_GRID.map((r) => r.slice());
  clash[0][0] = clash[0][1] = 5;
  const rInvalid = (await (await worker.fetch(new Request('https://api.test/api/v1/sudoku:solve', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ grid: { cells: clash } }),
  }), env)).json()) as { status: string; success: boolean };
  assert.equal(rInvalid.status, 'invalid');
  assert.equal(rInvalid.success, false);

  const stuck = EMPTY_GRID.map((r) => r.slice());
  stuck[0] = [1, 2, 3, 4, 5, 6, 7, 8, 0];
  stuck[1][8] = 9;
  const rNoSol = (await (await worker.fetch(new Request('https://api.test/api/v1/sudoku:solve', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ grid: { cells: stuck } }),
  }), env)).json()) as { status: string };
  assert.equal(rNoSol.status, 'no_solution');
});

test('rejects oversized uploads with 413 and sets CORS headers on preflight', async () => {
  const { env } = makeTestEnv({ MAX_UPLOAD_BYTES: '4' });
  const resp = await worker.fetch(makeReadingRequest(JPG, { status: null }), env);
  assert.equal(resp.status, 413);

  const preflight = await worker.fetch(new Request('https://api.test/api/v1/readings', {
    method: 'OPTIONS',
    headers: { Origin: 'https://sudokusolver.siliconseries.com' },
  }), env);
  assert.equal(preflight.status, 204);
  assert.equal(preflight.headers.get('Access-Control-Allow-Origin'), 'https://sudokusolver.siliconseries.com');
});
