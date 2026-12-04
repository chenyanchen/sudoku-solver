"""Export a local records.sqlite3 database to Cloudflare D1-compatible SQL.

Cloudflare D1 rejects explicit BEGIN/COMMIT statements in `wrangler d1 execute --file`,
so this script writes idempotent INSERT OR IGNORE statements in foreign-key order
(readings -> corrections -> rescores).

Usage:
    python scripts/export_d1_sql.py --db data/production/records.sqlite3 --out /tmp/d1_seed.sql
    npx wrangler d1 execute sudoku-solver-db --remote --file=/tmp/d1_seed.sql
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

TABLES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "readings",
        (
            "id", "token", "created_at", "image_sha256", "image_bytes", "width", "height",
            "detector", "status", "grid", "latency_ms", "ocr_model", "image_kept",
        ),
    ),
    (
        "corrections",
        ("id", "reading_id", "created_at", "grid"),
    ),
    (
        "rescores",
        (
            "id", "image_sha256", "reading_id", "created_at", "version",
            "detector", "status", "grid", "latency_ms", "ocr_model",
        ),
    ),
)


def _sql_literal(value: object) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        return repr(value)
    text = str(value).replace("'", "''")
    return f"'{text}'"


def export_sql(db_path: Path) -> str:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        lines: list[str] = []
        existing = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table, cols in TABLES:
            if table not in existing:
                continue
            col_list = ", ".join(cols)
            for row in conn.execute(f"SELECT {col_list} FROM {table} ORDER BY id"):
                values = list(row)
                # Normalize legacy status before 2026-10-15.
                if table == "readings" and values[8] == "solved":
                    values[8] = "unique"
                vals_sql = ", ".join(_sql_literal(v) for v in values)
                lines.append(f"INSERT OR IGNORE INTO {table} ({col_list}) VALUES ({vals_sql});")
        return "\n".join(lines) + ("\n" if lines else "")
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export records.sqlite3 to D1-compatible SQL.")
    parser.add_argument("--db", type=Path, default=Path("data/production/records.sqlite3"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if not args.db.is_file():
        raise SystemExit(f"Database not found: {args.db}")
    sql = export_sql(args.db)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(sql, encoding="utf-8")
    print(f"Wrote {sql.count(chr(10))} statements to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
