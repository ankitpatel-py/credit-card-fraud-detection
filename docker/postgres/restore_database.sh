#!/usr/bin/env bash

set -Eeuo pipefail

cd "$(dirname "$0")/../.."

BACKUP_DIR=$(cat backups/postgresql/latest_backup.txt)

DUMP="$BACKUP_DIR/fraud_detection.dump"

test -s "$DUMP"

sha256sum -c "$BACKUP_DIR/SHA256SUMS"

# Prevent restoring into an unexpected database.

IDENTITY=$(docker exec fraud-db-persistent \
    psql -X -qAt \
    -U fraud_admin \
    -d fraud_detection \
    -c "SELECT current_database();")

test "$IDENTITY" = "fraud_detection"

TABLE_COUNT=$(docker exec fraud-db-persistent \
    psql -X -qAt \
    -U fraud_admin \
    -d fraud_detection \
    -c "SELECT COUNT(*)
        FROM pg_tables
        WHERE schemaname = 'public';")

if [ "$TABLE_COUNT" != "0" ]; then

    echo "ERROR: Destination already contains tables."
    echo "Restore cancelled to prevent accidental replacement."

    exit 1
fi

echo "PASS: Destination database is empty"

docker exec -i fraud-db-persistent \
    pg_restore \
    -U fraud_admin \
    -d fraud_detection \
    --role=fraud_app \
    --no-owner \
    --no-privileges \
    --exit-on-error \
    --single-transaction \
    < "$DUMP"

echo "PASS: Database restored"

docker exec -i fraud-db-persistent \
    psql -X -qAt \
    -v ON_ERROR_STOP=1 \
    -U fraud_admin \
    -d fraud_detection \
    < docker/postgres/fingerprint.sql \
    > "$BACKUP_DIR/restored_fingerprint.txt"

diff -u \
    "$BACKUP_DIR/source_before.txt" \
    "$BACKUP_DIR/restored_fingerprint.txt"

echo "PASS: Source and restored fingerprints match"

docker exec fraud-db-persistent \
    psql -X \
    -v ON_ERROR_STOP=1 \
    -U fraud_admin \
    -d fraud_detection \
    -c "ANALYZE;"

echo ""
echo "ALL DATABASE RESTORATION CHECKS PASSED"
