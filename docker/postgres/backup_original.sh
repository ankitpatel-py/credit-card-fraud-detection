#!/usr/bin/env bash

set -Eeuo pipefail

cd "$(dirname "$0")/../.."

umask 077

STAMP=$(date -u +%Y%m%d_%H%M%S)

BACKUP_DIR="backups/postgresql/$STAMP"

mkdir -p "$BACKUP_DIR"

DUMP="$BACKUP_DIR/fraud_detection.dump"

echo "SOURCE DATABASE BACKUP"
echo "=============================="

echo "Host: 127.0.0.1"
echo "Database: fraud_detection"
echo "User: fraud_user"

# Source fingerprint before backup.

psql -X -qAt \
    -v ON_ERROR_STOP=1 \
    -h 127.0.0.1 \
    -p 5432 \
    -U fraud_user \
    -d fraud_detection \
    -W \
    -f docker/postgres/fingerprint.sql \
    > "$BACKUP_DIR/source_before.txt"

echo "PASS: Source fingerprint captured"

# Create custom-format archive.

pg_dump \
    -h 127.0.0.1 \
    -p 5432 \
    -U fraud_user \
    -d fraud_detection \
    -W \
    --format=custom \
    --file="$DUMP"

echo "PASS: Database archive created"

# Verify archive can be inspected.

pg_restore --list "$DUMP" \
    > "$BACKUP_DIR/archive_contents.txt"

test -s "$DUMP"
test -s "$BACKUP_DIR/archive_contents.txt"

echo "PASS: Backup archive readable"

# Verify source did not change during backup.

psql -X -qAt \
    -v ON_ERROR_STOP=1 \
    -h 127.0.0.1 \
    -p 5432 \
    -U fraud_user \
    -d fraud_detection \
    -W \
    -f docker/postgres/fingerprint.sql \
    > "$BACKUP_DIR/source_after.txt"

diff -u \
    "$BACKUP_DIR/source_before.txt" \
    "$BACKUP_DIR/source_after.txt"

echo "PASS: Source fingerprints match"

# Generate backup checksum.

sha256sum "$DUMP" \
    > "$BACKUP_DIR/SHA256SUMS"

sha256sum -c "$BACKUP_DIR/SHA256SUMS"

# Save path only after successful verification.

printf '%s\n' "$BACKUP_DIR" \
    > backups/postgresql/latest_backup.txt

echo ""
echo "Backup directory: $BACKUP_DIR"

ls -lh "$BACKUP_DIR"

echo ""
echo "ALL DATABASE BACKUP CHECKS PASSED"
