#!/usr/bin/env bash
# Backs up everything the stack cannot recreate — the PostgreSQL database and
# the uploaded documents in MinIO — and encrypts both before they touch disk.
#
#   deploy/backup.sh                 -> backups/<timestamp>/
#   deploy/backup.sh /mnt/offsite    -> /mnt/offsite/<timestamp>/
#
# Run from the repository root (where docker-compose.yml lives).
#
# Encryption: every GSTIN, address, amount and invoice scan in the business is
# in this backup, so it is never written in clear. Both artefacts are
# AES-256-CBC with a PBKDF2-derived key (200k iterations, salted) under
# BACKUP_PASSPHRASE from .env. Lose the passphrase and the backup is noise —
# keep it somewhere other than the server the backup came from.
#
# Redis is deliberately not backed up: it holds the OCR queue and the login
# limiter, both safe to lose — a queued job is re-runnable from /documents.
#
# A backup nobody has restored is a hope, not a backup. deploy/restore.sh is
# the other half, and CI restores every backup it takes.

set -euo pipefail

DEST_ROOT="${1:-backups}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
DEST="${DEST_ROOT}/${STAMP}"
mkdir -p "${DEST}"

if [ -f .env ]; then
  set -a; . ./.env; set +a
fi
PGUSER="${POSTGRES_USER:-einvoice}"
PGDB="${POSTGRES_DB:-einvoice}"
: "${POSTGRES_PASSWORD:?POSTGRES_PASSWORD must be set (in .env)}"
: "${MINIO_ROOT_PASSWORD:?MINIO_ROOT_PASSWORD must be set (in .env)}"
: "${BACKUP_PASSPHRASE:?BACKUP_PASSPHRASE must be set (in .env) — backups are never written in clear}"
MINIO_USER="${MINIO_ROOT_USER:-einvoice}"
BUCKET="${S3_BUCKET:-einvoice-documents}"

# The same options restore.sh uses; change them in both places or not at all.
encrypt() { openssl enc -aes-256-cbc -pbkdf2 -iter 200000 -salt -pass env:BACKUP_PASSPHRASE; }

echo "database  -> ${DEST}/db.dump.enc"
docker compose exec -T -e PGPASSWORD="${POSTGRES_PASSWORD}" db \
  pg_dump -U "${PGUSER}" -d "${PGDB}" -Fc | encrypt > "${DEST}/db.dump.enc"

echo "documents -> ${DEST}/documents.tar.enc"
# Mirror the bucket into a temporary directory inside the mc container's
# volume, tar it out through stdout, encrypt on this side. Nothing in clear
# lands on this host's disk at any point.
docker compose run --rm -T \
  --entrypoint sh minio/mc -c "
    mc alias set local http://minio:9000 '${MINIO_USER}' '${MINIO_ROOT_PASSWORD}' >/dev/null &&
    mkdir -p /tmp/docs && mc mirror --quiet local/${BUCKET} /tmp/docs >/dev/null &&
    tar -C /tmp/docs -cf - ." | encrypt > "${DEST}/documents.tar.enc"

{
  echo "created_utc=${STAMP}"
  echo "database=${PGDB}"
  echo "bucket=${BUCKET}"
  echo "cipher=aes-256-cbc pbkdf2 iter=200000"
  echo "db_dump_bytes=$(wc -c < "${DEST}/db.dump.enc")"
  echo "documents_bytes=$(wc -c < "${DEST}/documents.tar.enc")"
} > "${DEST}/MANIFEST"

chmod 600 "${DEST}"/*.enc
cat "${DEST}/MANIFEST"
echo "backup complete: ${DEST}"
