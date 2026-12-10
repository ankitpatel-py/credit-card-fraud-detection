import hashlib
import json
import os
import shutil
import sqlite3

from datetime import datetime, timezone
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]

TRACKING_DIR = BASE_DIR / "tracking"

BACKUP_ROOT = BASE_DIR / "backups/mlflow"


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def artifact_manifest(directory):

    manifest = {}

    for path in sorted(directory.rglob("*")):

        if path.is_symlink():

            raise RuntimeError(
                f"Unexpected symbolic link: {path}"
            )

        if path.is_file():

            relative = path.relative_to(
                directory
            ).as_posix()

            manifest[relative] = {
                "size": path.stat().st_size,
                "sha256": sha256(path)
            }

    return manifest


def verify_sqlite(path):

    uri = path.resolve().as_uri() + "?mode=ro"

    with sqlite3.connect(
        uri,
        uri=True
    ) as connection:

        integrity = connection.execute(
            "PRAGMA integrity_check"
        ).fetchall()

        foreign_keys = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

    assert integrity == [("ok",)], integrity

    assert not foreign_keys, foreign_keys


def main():

    os.umask(0o077)

    database = TRACKING_DIR / "mlflow.db"

    artifacts = TRACKING_DIR / "artifacts"

    assert database.is_file()

    assert artifacts.is_dir()

    stamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    destination = BACKUP_ROOT / stamp

    destination.mkdir(
        parents=True,
        exist_ok=False
    )

    copied_db = destination / "mlflow.db"

    copied_artifacts = destination / "artifacts"

    print("\nMLFLOW BACKUP")
    print("=" * 65)

    verify_sqlite(database)

    print("PASS: Source SQLite integrity")

    source_uri = (
        database.resolve().as_uri()
        + "?mode=ro"
    )

    source = sqlite3.connect(
        source_uri,
        uri=True
    )

    target = sqlite3.connect(copied_db)

    try:

        source.backup(target)

    finally:

        target.close()
        source.close()

    verify_sqlite(copied_db)

    print("PASS: SQLite backup integrity")

    before = artifact_manifest(artifacts)

    shutil.copytree(
        artifacts,
        copied_artifacts
    )

    copied = artifact_manifest(
        copied_artifacts
    )

    after = artifact_manifest(artifacts)

    assert before == copied == after

    print("PASS: All artifact files preserved")

    inventory = (
        BASE_DIR
        / "reports/docker"
        / "mlflow_source_inventory.json"
    )

    shutil.copy2(
        inventory,
        destination / "source_inventory.json"
    )

    manifest = {
        "created_at": stamp,
        "database_sha256": sha256(copied_db),
        "inventory_sha256": sha256(
            destination / "source_inventory.json"
        ),
        "artifact_count": len(copied),
        "artifact_bytes": sum(
            item["size"]
            for item in copied.values()
        ),
        "artifacts": copied
    }

    (destination / "manifest.json").write_text(
        json.dumps(
            manifest,
            indent=2,
            sort_keys=True
        )
    )

    (BACKUP_ROOT / "latest_backup.txt").write_text(
        str(destination.relative_to(BASE_DIR))
        + "\n"
    )

    print("Artifact count:", len(copied))

    print(
        "Artifact size (MB):",
        round(
            manifest["artifact_bytes"]
            / 1024**2,
            2
        )
    )

    print("Backup directory:", destination)

    print(
        "\nALL MLFLOW BACKUP CHECKS PASSED"
    )


if __name__ == "__main__":

    main()
