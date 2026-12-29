-- D1 schema of the site's records (migrated 1:1 from the old server's records.sqlite3).
-- Privacy invariant: no IP addresses and no original file names are stored.

CREATE TABLE IF NOT EXISTS readings (
    id INTEGER PRIMARY KEY,
    token TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    image_sha256 TEXT NOT NULL,
    image_bytes INTEGER NOT NULL,
    width INTEGER,
    height INTEGER,
    detector TEXT,
    status TEXT,
    grid TEXT,
    latency_ms REAL NOT NULL,
    ocr_model TEXT,
    image_kept INTEGER NOT NULL  -- 0: not kept, 1: in R2, 2: moved to the data lake
);
CREATE INDEX IF NOT EXISTS readings_image ON readings (image_sha256);
CREATE INDEX IF NOT EXISTS readings_created ON readings (created_at);

CREATE TABLE IF NOT EXISTS corrections (
    id INTEGER PRIMARY KEY,
    reading_id INTEGER NOT NULL REFERENCES readings (id),
    created_at TEXT NOT NULL,
    grid TEXT NOT NULL,
    rules TEXT  -- cages and regions, only if the uploader changed them; databases from before: ALTER TABLE corrections ADD COLUMN rules TEXT
);

CREATE TABLE IF NOT EXISTS rescores (
    id INTEGER PRIMARY KEY,
    image_sha256 TEXT NOT NULL,
    reading_id INTEGER NOT NULL REFERENCES readings (id),
    created_at TEXT NOT NULL,
    version TEXT NOT NULL,
    detector TEXT,
    status TEXT,
    grid TEXT,
    latency_ms REAL NOT NULL,
    ocr_model TEXT
);
CREATE INDEX IF NOT EXISTS rescores_image ON rescores (image_sha256);

-- The one row of the public stats, counted again when it is 10 minutes old.
CREATE TABLE IF NOT EXISTS stats_cache (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    counted_at INTEGER NOT NULL,
    solved INTEGER NOT NULL,
    total INTEGER NOT NULL,
    percentage REAL NOT NULL
);
