#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! -f "$1" ]]; then
  echo "Usage: $0 BACKUP_FILE" >&2
  exit 2
fi

backup="$(realpath "$1")"
case "$backup" in
  *.sqlite3|*.db)
    python - "$backup" <<'PY'
import sqlite3
import sys
import tempfile
from pathlib import Path

backup = Path(sys.argv[1])
with tempfile.TemporaryDirectory(prefix="orch-restore-check-") as directory:
    restored = Path(directory) / "restored.db"
    with sqlite3.connect(backup) as source, sqlite3.connect(restored) as target:
        source.backup(target)
    with sqlite3.connect(restored) as check:
        result = check.execute("PRAGMA integrity_check").fetchone()[0]
        if result != "ok":
            raise SystemExit(result)
        tables = {row[0] for row in check.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "blackboard_events" not in tables or "file_locks" not in tables:
            raise SystemExit("restored database is missing coordination tables")
print("SQLite restore check passed")
PY
    ;;
  *.dump|*.backup)
    command -v pg_restore >/dev/null || { echo "pg_restore is required" >&2; exit 1; }
    pg_restore --list "$backup" >/dev/null
    echo "PostgreSQL archive is readable. Restore it into a disposable database with pg_restore to test recovery."
    ;;
  *)
    echo "Unrecognized backup extension: $backup" >&2
    exit 2
    ;;
esac
