#!/usr/bin/env python3
"""Copy a stopped SQLite coordination database into an empty PostgreSQL database."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from orch.coordination_migration import migrate_sqlite_coordination_to_postgres
from orch.storage import PostgresBlackboardStore


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite_database", type=Path, help="path to the SQLite coordination.db")
    args = parser.parse_args()

    database_url = os.getenv("ORCH_COORDINATION_DATABASE_URL", "").strip()
    database_url_file = os.getenv("ORCH_COORDINATION_DATABASE_URL_FILE", "").strip()
    if database_url and database_url_file:
        parser.error("set only one of ORCH_COORDINATION_DATABASE_URL or ORCH_COORDINATION_DATABASE_URL_FILE")
    if database_url_file:
        database_url = Path(database_url_file).expanduser().read_text(encoding="utf-8").strip()
    if not database_url.startswith(("postgres://", "postgresql://")):
        parser.error("set ORCH_COORDINATION_DATABASE_URL to the PostgreSQL destination")

    target = PostgresBlackboardStore(database_url)
    try:
        counts = migrate_sqlite_coordination_to_postgres(args.sqlite_database, target)
    finally:
        target.close()
    for table, count in counts.items():
        print(f"{table}: {count} rows copied")
    print("Migration completed; validate the target before switching ORCH_COORDINATION_DATABASE_URL.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
