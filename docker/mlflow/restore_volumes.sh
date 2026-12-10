#!/usr/bin/env bash

set -Eeuo pipefail

cd "$(dirname "$0")/../.."

BACKUP_DIR=$(cat backups/mlflow/latest_backup.txt)

BACKUP_DIR=$(realpath "$BACKUP_DIR")

test -s "$BACKUP_DIR/mlflow.db"

test -s "$BACKUP_DIR/manifest.json"

test -d "$BACKUP_DIR/artifacts"

if docker container inspect \
    fraud-mlflow-persistent >/dev/null 2>&1
then

    echo "ERROR: MLflow destination container exists."
    echo "Restore cancelled."

    exit 1
fi

docker run --rm -i \
    --network none \
    --user 0:0 \
    --mount "type=bind,source=$BACKUP_DIR,target=/backup,readonly" \
    --mount type=volume,source=fraud-mlflow-db,target=/mlflow/db \
    --mount type=volume,source=fraud-mlflow-artifacts,target=/mlflow/artifacts \
    fraud-mlflow-runtime:1.0.0 \
    python - <<'PY'
import hashlib
import json
import os
import shutil
import sqlite3

from pathlib import Path

backup = Path("/backup")

db_dir = Path("/mlflow/db")

artifact_dir = Path("/mlflow/artifacts")


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def manifest(root):

    return {
        path.relative_to(root).as_posix(): {
            "size": path.stat().st_size,
            "sha256": sha256(path)
        }
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


if any(db_dir.iterdir()):

    raise RuntimeError(
        "Database volume is not empty"
    )

if any(artifact_dir.iterdir()):

    raise RuntimeError(
        "Artifact volume is not empty"
    )

print("PASS: Destination volumes are empty")

expected = json.loads(
    (backup / "manifest.json").read_text()
)

assert sha256(
    backup / "mlflow.db"
) == expected["database_sha256"]

assert manifest(
    backup / "artifacts"
) == expected["artifacts"]

print("PASS: Backup checksums verified")

shutil.copy2(
    backup / "mlflow.db",
    db_dir / "mlflow.db"
)

shutil.copytree(
    backup / "artifacts",
    artifact_dir,
    dirs_exist_ok=True
)

assert sha256(
    db_dir / "mlflow.db"
) == expected["database_sha256"]

assert manifest(
    artifact_dir
) == expected["artifacts"]

print("PASS: Backup contents copied exactly")

with sqlite3.connect(
    "file:/mlflow/db/mlflow.db?mode=ro",
    uri=True
) as connection:

    assert connection.execute(
        "PRAGMA integrity_check"
    ).fetchall() == [("ok",)]

print("PASS: Restored SQLite database integrity")

for root in [db_dir, artifact_dir]:

    os.chown(root, 10001, 10001)

    root.chmod(0o700)

    for path in root.rglob("*"):

        os.chown(
            path,
            10001,
            10001
        )

        if path.is_dir():

            path.chmod(0o700)

        else:

            path.chmod(0o600)

print("PASS: Non-root volume ownership configured")

print("\nALL MLFLOW VOLUME RESTORE CHECKS PASSED")
PY
