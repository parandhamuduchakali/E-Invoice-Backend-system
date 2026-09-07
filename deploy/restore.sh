#!/usr/bin/env bash
# Restores a backup taken by deploy/backup.sh into the running stack.
#
#   deploy/restore.sh backups/20260907T101500Z
#
# This REPLACES the current database and document bucket with the backup's
# contents. It stops the API and worker first so nothing writes mid-restore,
# and starts them again afterwards. Take a fresh backup before restoring an old
# one if there is any chance you want today's data back.
#
# Needs the BACKUP_PASSPHRASE the backup was taken with (from .env).

set -euo pipefail

SRC="${1:?usage: deploy/restore.sh <backup directory>}"
[ -f "${SRC}/db.dump.enc" ] || { echo "no db.dump.enc in ${SRC}" >&2; exit 1; }
[ -f "${SRC}/MANIFEST" ] || echo "warning: ${SRC} has no MANIFEST; restoring anyway" >&2

if [ -f .env ]; then
  set -a; . ./.env; set +a
fi
PGUSER="${POSTGRES_USER:-einvoice}"
PGDB="${POSTGRES_DB:-einvoice}"
: "${POSTGRES_PASSWORD:?POSTGRES_PASSWORD must be set (in .env)}"
: "${MINIO_ROOT_PASSWORD:?MINIO_ROOT_PASSWORD must be set (in .env)}"
: "${BACKUP_PASSPHRASE:?BACKUP_PASSPHRASE must be set (in .env)}"
MINIO_USER="${MINIO_ROOT_USER:-einvoice}"
BUCKET="${S3_BUCKET:-einvoice-documents}"

decrypt() { openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass env:BACKUP_PASSPHRASE; }

# Fail on a wrong passphrase before anything is stopped or dropped.
if ! decrypt < "${SRC}/db.dump.enc" | head -c 5 | grep -q "PGDMP"; then
  echo "could not decrypt ${SRC}/db.dump.enc — wrong BACKUP_PASSPHRASE?" >&2
  exit 1
fi

echo "stopping api and worker so nothing writes during the restore"
docker compose stop api worker >/dev/null

echo "database  <- ${SRC}/db.dump.enc"
# --clean --if-exists drops each object before recreating it, so the result is
# the backup and only the backup. --no-owner because the role that dumped may
# not be the role restoring.
decrypt < "${SRC}/db.dump.enc" | docker compose exec -T -e PGPASSWORD="${POSTGRES_PASSWORD}" db \
  pg_restore -U "${PGUSER}" -d "${PGDB}" --clean --if-exists --no-owner --exit-on-error

if [ -f "${SRC}/documents.tar.enc" ]; then
  echo "documents <- ${SRC}/documents.tar.enc"
  decrypt < "${SRC}/documents.tar.enc" | docker compose run --rm -T \
    --entrypoint sh minio/mc -c "
      mc alias set local http://minio:9000 '${MINIO_USER}' '${MINIO_ROOT_PASSWORD}' >/dev/null &&
      mkdir -p /tmp/docs && tar -C /tmp/docs -xf - &&
      mc mirror --quiet --remove --overwrite /tmp/docs local/${BUCKET}"
else
  echo "no documents.tar.enc in ${SRC}; bucket left as it is"
fi

echo "starting api and worker"
docker compose start api worker >/dev/null

# The API runs `alembic upgrade head` on start, so a backup from an older
# schema is migrated forward automatically. Confirm it came up.
for _ in $(seq 1 30); do
  if docker compose exec -T api curl -fsS http://127.0.0.1:8000/ready >/dev/null 2>&1; then
    echo "restore complete; api is ready"
    exit 0
  fi
  sleep 2
done
echo "api did not report ready within 60s — check: docker compose logs api" >&2
exit 1
