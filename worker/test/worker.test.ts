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
    async put(key: string, value: ArrayBuffer | Uint8Array) {
      store.set(key, value instanceof Uint8Array ? new Uint8Array(value) : new Uint8Array(value));
    },
    async get(key: string) {
      const data = store.get(key);
      return data ? { body: new Response(data.slice()).body! } : null;
    },
    async delete(key: string) {
      store.delete(key);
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

/** The stats counted now, not the cached ones. */
async function freshStats(env: Env, db: DatabaseSync): Promise<{ solved: number; total: number; percentage: number }> {
  db.exec('DELETE FROM stats_cache');
  return (await (await worker.fetch(new Request('https://api.test/api/v1/stats'), env)).json()) as {
    solved: number; total: number; percentage: number;
  };
}

function gridWithGivens(count: number): number[][] {
  return Array.from({ length: 9 }, (_, r) =>
    Array.from({ length: 9 }, (_, c) => (r * 9 + c < count ? 1 : 0)),
  );
}

test('readings deduplicate images in R2 and stats count each image by its latest outcome', async () => {
  const { env, bucket, db } = makeTestEnv();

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
  await worker.fetch(makeReadingRequest(PNG, { detector: 'grid_cnn', status: 'ambiguous', grid: gridWithGivens(17), latency_ms: 80 }), env);

  // 3. Image C: ambiguous with 16 givens -> does NOT count as solved.
  const imgC = new Uint8Array([0xff, 0xd8, 0xff, 9, 9, 9]);
  await worker.fetch(makeReadingRequest(imgC, { detector: 'opencv', status: 'ambiguous', grid: gridWithGivens(16), latency_ms: 50 }), env);

  assert.deepEqual(await freshStats(env, db), { solved: 2, total: 3, percentage: 66.7 });

  // 4. Unchanged feedback keeps A solved; changed feedback marks A unsolved.
  let fb = await worker.fetch(new Request('https://api.test/api/v1/sudoku:feedback', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ token: tokenA, grid: { cells: EMPTY_GRID } }),
  }), env);
  assert.equal(fb.status, 200);
  assert.equal((await freshStats(env, db)).solved, 2);

  const fixed = EMPTY_GRID.map((row) => row.slice());
  fixed[0][0] = 5;
  fixed[0][8] = 5; // a player's mistake in the image: the correction is kept all the same
  fb = await worker.fetch(new Request('https://api.test/api/v1/sudoku:feedback', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ token: tokenA, grid: { cells: fixed } }),
  }), env);
  assert.equal(fb.status, 200);
  assert.equal((await freshStats(env, db)).solved, 1);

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

test('an archived upload leaves R2 and its budget, and is not stored again', async () => {
  const { env, bucket, db } = makeTestEnv({ ADMIN_TOKEN: 'secret-token', MAX_KEPT_BYTES: '12', MAX_DAILY_KEPT_BYTES: '16' });
  const kept = () => db.prepare('SELECT image_kept FROM readings ORDER BY id').all().map((r) => r.image_kept);
  await worker.fetch(makeReadingRequest(JPG, { status: null }), env);
  await worker.fetch(makeReadingRequest(PNG, { status: null }), env);
  assert.deepEqual(kept(), [1, 0]);

  const [key] = bucket.keys();
  const remove = (headers: Record<string, string>, path = key) =>
    worker.fetch(new Request(`https://api.test/api/v1/admin/${path}`, { method: 'DELETE', headers }), env);
  assert.equal((await remove({})).status, 401);
  assert.equal((await remove({ Authorization: 'Bearer secret-token' }, 'uploads')).status, 404);
  assert.equal(bucket.size, 1);
  assert.equal((await remove({ Authorization: 'Bearer secret-token' })).status, 200);
  assert.equal(bucket.size, 0);

  await worker.fetch(makeReadingRequest(JPG, { status: null }), env);
  assert.equal(bucket.size, 0);
  await worker.fetch(makeReadingRequest(PNG, { status: null }), env);
  assert.equal(bucket.size, 1);
  assert.deepEqual(kept(), [2, 0, 2, 1]);
  // The day still counts what was archived.
  await worker.fetch(makeReadingRequest(new Uint8Array([0xff, 0xd8, 0xff, 7]), { status: null }), env);
  assert.equal(bucket.size, 1);
});

test('images over the daily or the total budget are not kept, but their readings are recorded', async () => {
  const image = (n: number) => new Uint8Array([0xff, 0xd8, 0xff, n, 0, 0, 0, 0, 0, 0]); // 10 bytes
  const kept = (db: DatabaseSync) => db.prepare('SELECT image_kept FROM readings ORDER BY id').all().map((r) => r.image_kept);
  const upload = async (env: Env, n: number) =>
    assert.equal((await worker.fetch(makeReadingRequest(image(n), { status: null }), env)).status, 200);

  // A day takes two; an image already kept costs nothing.
  const daily = makeTestEnv({ MAX_DAILY_KEPT_BYTES: '20', MAX_KEPT_BYTES: '1000' });
  for (const n of [1, 1, 2, 3, 1]) await upload(daily.env, n);
  assert.deepEqual(kept(daily.db), [1, 1, 1, 0, 1]);
  assert.equal(daily.bucket.size, 2);
  // The next day has its own budget, and takes the refused image.
  daily.db.exec("UPDATE readings SET created_at = '2026-01-01T00:00:00+00:00'");
  await upload(daily.env, 3);
  assert.equal(daily.bucket.size, 3);

  // The total counts every day.
  const total = makeTestEnv({ MAX_DAILY_KEPT_BYTES: '1000', MAX_KEPT_BYTES: '20' });
  for (const n of [1, 2]) await upload(total.env, n);
  total.db.exec("UPDATE readings SET created_at = '2026-01-01T00:00:00+00:00'");
  await upload(total.env, 3);
  assert.deepEqual(kept(total.db), [1, 1, 0]);

  // Uploads at once cannot overrun it.
  const burst = makeTestEnv({ MAX_DAILY_KEPT_BYTES: '20', MAX_KEPT_BYTES: '1000' });
  await Promise.all([1, 2, 3, 4, 5].map((n) => upload(burst.env, n)));
  assert.equal(burst.bucket.size, 2);
});

test('an image R2 fails to take is recorded as not kept and frees its budget', async () => {
  const { env, bucket, db } = makeTestEnv({ MAX_DAILY_KEPT_BYTES: '8', MAX_KEPT_BYTES: '8' });
  const put = env.BUCKET!.put;
  env.BUCKET!.put = async () => { throw new Error('R2 down'); };
  assert.equal((await worker.fetch(makeReadingRequest(JPG, { status: null }), env)).status, 200);
  assert.equal(db.prepare('SELECT image_kept FROM readings').get()!.image_kept, 0);
  env.BUCKET!.put = put;
  await worker.fetch(makeReadingRequest(JPG, { status: null }), env);
  assert.equal(bucket.size, 1);
});

test('stats are counted once per 10 minutes, and again after a rescore', async () => {
  const { env, db } = makeTestEnv({ ADMIN_TOKEN: 'secret-token' });
  const total = async () =>
    ((await (await worker.fetch(new Request('https://api.test/api/v1/stats'), env)).json()) as { total: number }).total;
  assert.equal(await total(), 0);
  await worker.fetch(makeReadingRequest(JPG, { status: null }), env);
  assert.equal(await total(), 0);
  db.exec('UPDATE stats_cache SET counted_at = counted_at - 601');
  assert.equal(await total(), 1);
  await worker.fetch(makeReadingRequest(PNG, { status: null }), env);
  await worker.fetch(new Request('https://api.test/api/v1/admin/rescores', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Authorization: 'Bearer secret-token' },
    body: JSON.stringify({ version: 'r2', items: [] }),
  }), env);
  assert.equal(await total(), 2);
});

test('sudoku:solve tells conflicts from other unsolvable puzzles, and refuses what is no grid', async () => {
  const { env } = makeTestEnv();
  const clash = EMPTY_GRID.map((r) => r.slice());
  clash[0][0] = clash[0][1] = 5;
  const rClash = (await (await worker.fetch(new Request('https://api.test/api/v1/sudoku:solve', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ grid: { cells: clash } }),
  }), env)).json()) as { status: string; success: boolean; conflicts: number[][] };
  assert.equal(rClash.status, 'unsolvable');
  assert.equal(rClash.success, false);
  assert.deepEqual(rClash.conflicts, [[0, 0], [0, 1]]);

  const stuck = EMPTY_GRID.map((r) => r.slice());
  stuck[0] = [1, 2, 3, 4, 5, 6, 7, 8, 0];
  stuck[1][8] = 9;
  const rNoSol = (await (await worker.fetch(new Request('https://api.test/api/v1/sudoku:solve', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ grid: { cells: stuck } }),
  }), env)).json()) as { status: string; conflicts: number[][] };
  assert.equal(rNoSol.status, 'unsolvable');
  assert.deepEqual(rNoSol.conflicts, []);

  const six = [[1, 5, 0, 0, 0, 3], [0, 3, 0, 0, 2, 0], [0, 6, 0, 0, 1, 0], [3, 0, 0, 0, 0, 0], [0, 0, 5, 0, 0, 1], [0, 0, 3, 2, 0, 0]];
  const rSix = (await (await worker.fetch(new Request('https://api.test/api/v1/sudoku:solve', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ grid: { cells: six } }),
  }), env)).json()) as { status: string };
  assert.equal(rSix.status, 'unique');
  const read = await worker.fetch(makeReadingRequest(PNG, { detector: 'grid_cnn', status: 'unique', grid: six, latency_ms: 40 }), env);
  assert.equal(read.status, 200);

  const noGrid = await worker.fetch(new Request('https://api.test/api/v1/sudoku:solve', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ grid: { cells: [[1, 2], [2, 1]] } }),
  }), env);
  assert.equal(noGrid.status, 422);
});

test('cages and regions: solved with, refused if malformed, kept with a correction only if the uploader changed them', async () => {
  const { env, db } = makeTestEnv();
  const post = (path: string, body: unknown) => worker.fetch(new Request(`https://api.test/api/v1/${path}`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  }), env);
  const cages = [{ cells: [[0, 0], [0, 1]], total: 18 }];
  const impossible = await (await post('sudoku:solve', { grid: { cells: EMPTY_GRID }, rules: { cages } })).json() as Record<string, unknown>;
  assert.deepEqual([impossible.status, impossible.doubtful], ['unsolvable', [0]]);
  assert.equal((await post('sudoku:solve', { grid: { cells: EMPTY_GRID }, rules: { cages: [...cages, ...cages] } })).status, 422);

  const reading = await worker.fetch(makeReadingRequest(JPG, { detector: 'grid_cnn', status: 'unique', grid: EMPTY_GRID, latency_ms: 40 }), env);
  const { token } = (await reading.json()) as { token: string };
  const rules = () => db.prepare('SELECT rules FROM corrections ORDER BY id DESC').get() as { rules: string | null };
  assert.equal((await post('sudoku:feedback', { token, grid: { cells: EMPTY_GRID } })).status, 200);
  assert.equal(rules().rules, null);
  assert.equal((await freshStats(env, db)).solved, 1);
  assert.equal((await post('sudoku:feedback', { token, grid: { cells: EMPTY_GRID }, rules: { cages } })).status, 200);
  assert.deepEqual(JSON.parse(rules().rules!), { cages });
  assert.equal((await freshStats(env, db)).solved, 0, 'a sum was misread');
  assert.equal((await post('sudoku:feedback', { token, grid: { cells: EMPTY_GRID }, rules: { cages: 'x' } })).status, 422);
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
