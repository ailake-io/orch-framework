#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
env_file="${ORCH_COORDINATION_ENV_FILE:-$repo_root/deploy/.env}"
compose_file="$repo_root/deploy/coordination-compose.yml"
backup_dir="${ORCH_BACKUP_DIR:-$repo_root/backups/coordination}"
retention_days="${ORCH_BACKUP_RETENTION_DAYS:-30}"
timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
if ! [[ "$retention_days" =~ ^[0-9]+$ ]] || [[ "$retention_days" -lt 1 ]]; then
  echo "ORCH_BACKUP_RETENTION_DAYS must be a positive integer" >&2
  exit 2
fi
mkdir -p "$backup_dir"
chmod 700 "$backup_dir"
umask 077

database_url="${ORCH_COORDINATION_DATABASE_URL:-}"
database_url_file="${ORCH_COORDINATION_DATABASE_URL_FILE:-}"
if [[ -z "$database_url" && -z "$database_url_file" && -f "$env_file" ]]; then
  database_url="$(sed -n 's/^ORCH_COORDINATION_DATABASE_URL=//p' "$env_file" | tail -n 1)"
  database_url_file="$(sed -n 's/^ORCH_COORDINATION_DATABASE_URL_FILE=//p' "$env_file" | tail -n 1)"
fi
if [[ -z "$database_url" && -n "$database_url_file" ]]; then
  if [[ -f "$database_url_file" ]]; then
    database_url="$(cat "$database_url_file")"
  else
    database_url="$(docker compose --env-file "$env_file" -f "$compose_file" exec -T orch-coordination cat "$database_url_file" | tr -d '\r\n')"
  fi
fi

if [[ -n "$database_url" ]]; then
  command -v pg_dump >/dev/null || { echo "pg_dump is required for PostgreSQL backups" >&2; exit 1; }
  output="$backup_dir/coordination-$timestamp.dump"
  # Keep the password out of pg_dump's argv (visible to other users via ps): pass it via PGPASSWORD.
  if [[ "$database_url" =~ ^(postgres(ql)?://)([^:@/]+):([^@]*)@(.*)$ ]]; then
    encoded_password="${BASH_REMATCH[4]}"
    PGPASSWORD="$(printf '%b' "${encoded_password//%/\\x}")"
    export PGPASSWORD
    database_url="${BASH_REMATCH[1]}${BASH_REMATCH[3]}@${BASH_REMATCH[5]}"
  fi
  pg_dump --format=custom --no-owner --no-acl --file="$output" "$database_url"
  unset PGPASSWORD
  command -v pg_restore >/dev/null || { echo "pg_restore is required to validate the archive" >&2; exit 1; }
  pg_restore --list "$output" >/dev/null
else
  output="$backup_dir/coordination-$timestamp.sqlite3"
  temp_name="coordination-backup-$timestamp.sqlite3"
  ready=0
  for _attempt in $(seq 1 30); do
    if docker compose --env-file "$env_file" -f "$compose_file" exec -T orch-coordination \
      python -c 'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8766/readyz", timeout=2)' >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 1
  done
  if [[ "$ready" -ne 1 ]]; then
    echo "coordination service did not become ready; no SQLite backup was created" >&2
    exit 1
  fi
  docker compose --env-file "$env_file" -f "$compose_file" exec -T orch-coordination \
    python -c 'import sqlite3,sys; source=sqlite3.connect("/var/lib/orch/coordination.db"); target=sqlite3.connect(sys.argv[1]); source.backup(target); target.close(); source.close()' "/var/lib/orch/$temp_name"
  docker compose --env-file "$env_file" -f "$compose_file" cp "orch-coordination:/var/lib/orch/$temp_name" "$output"
  docker compose --env-file "$env_file" -f "$compose_file" exec -T orch-coordination rm -f "/var/lib/orch/$temp_name"
  python -c 'import sqlite3,sys; db=sqlite3.connect(sys.argv[1]); result=db.execute("PRAGMA integrity_check").fetchone()[0]; db.close(); print(result); sys.exit(result != "ok")' "$output"
fi

chmod 600 "$output"
find "$backup_dir" -maxdepth 1 -type f \( -name 'coordination-*.sqlite3' -o -name 'coordination-*.dump' \) \
  -mtime "+$retention_days" -delete
echo "Backup created and checked: $output"
