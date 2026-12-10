import json
import subprocess
from pathlib import Path

import requests

from src.config import BASE_DIR


DATABASE_CONTAINER = "fraud-db-persistent"

API_CONTAINER = "fraud-api-persistent"

VOLUME_NAME = "fraud-postgres-data"

PERSISTENT_URL = "http://127.0.0.1:8003"

ORIGINAL_URL = "http://127.0.0.1:8001"


def execute(command, input_data=None):

    result = subprocess.run(
        command,
        cwd=BASE_DIR,
        input=input_data,
        capture_output=True,
        text=True,
        timeout=120
    )

    if result.returncode != 0:

        raise RuntimeError(result.stderr)

    return result.stdout.strip()


def sql(query):

    return execute([
        "docker", "exec",
        DATABASE_CONTAINER,
        "psql", "-X", "-qAt",
        "-v", "ON_ERROR_STOP=1",
        "-U", "fraud_admin",
        "-d", "fraud_detection",
        "-c", query
    ])


def fingerprint():

    source = (
        BASE_DIR
        / "docker/postgres/fingerprint.sql"
    ).read_text()

    return execute(
        [
            "docker", "exec", "-i",
            DATABASE_CONTAINER,
            "psql", "-X", "-qAt",
            "-v", "ON_ERROR_STOP=1",
            "-U", "fraud_admin",
            "-d", "fraud_detection"
        ],
        input_data=source
    )


def get(url, endpoint):

    response = requests.get(
        url + endpoint,
        timeout=30
    )

    response.raise_for_status()

    return response.json()


def main():

    print("\nPOSTGRESQL MIGRATION VERIFICATION")
    print("=" * 65)

    backup_dir = Path(
        (
            BASE_DIR
            / "backups/postgresql/latest_backup.txt"
        ).read_text().strip()
    )

    backup_dir = BASE_DIR / backup_dir

    # TEST 1: Backup integrity

    execute([
        "sha256sum", "-c",
        str(backup_dir / "SHA256SUMS")
    ])

    print("PASS: Backup SHA-256 integrity")

    # TEST 2: Archive validity

    execute([
        "pg_restore", "--list",
        str(backup_dir / "fraud_detection.dump")
    ])

    print("PASS: PostgreSQL archive readable")

    # TEST 3: Source consistency

    original = (
        backup_dir / "source_before.txt"
    ).read_text().strip()

    assert original == (
        backup_dir / "source_after.txt"
    ).read_text().strip()

    print("PASS: Source backup fingerprints match")

    # TEST 4: Initial restoration parity

    assert original == (
        backup_dir / "restored_fingerprint.txt"
    ).read_text().strip()

    print("PASS: Restored database fingerprint matches")

    # TEST 5: Named volume

    execute([
        "docker", "volume", "inspect",
        VOLUME_NAME
    ])

    print("PASS: Persistent named volume exists")

    # TEST 6: Correct database mount

    container = json.loads(
        execute([
            "docker", "inspect",
            DATABASE_CONTAINER
        ])
    )[0]

    assert any(
        mount["Type"] == "volume"
        and mount["Name"] == VOLUME_NAME
        and mount["Destination"] ==
            "/var/lib/postgresql"
        for mount in container["Mounts"]
    )

    print("PASS: PostgreSQL volume mount")

    # TEST 7: Persistent database readiness

    assert container["State"]["Running"]

    execute([
        "docker", "exec",
        DATABASE_CONTAINER,
        "pg_isready",
        "-U", "fraud_admin",
        "-d", "fraud_detection"
    ])

    print("PASS: Persistent database running")

    # TEST 8: Application tables

    tables = set(
        sql("""
            SELECT tablename
            FROM pg_tables
            WHERE schemaname = 'public';
        """).splitlines()
    )

    assert {
        "transactions",
        "predictions",
        "fraud_alerts"
    }.issubset(tables)

    print("PASS: Application tables preserved")

    # TEST 9: Non-superuser role

    privileges = sql("""
        SELECT
            rolsuper,
            rolcreatedb,
            rolcreaterole
        FROM pg_roles
        WHERE rolname = 'fraud_app';
    """)

    assert privileges == "f|f|f"

    print("PASS: Restricted application role")

    # TEST 10: Table ownership

    owners = sql("""
        SELECT DISTINCT tableowner
        FROM pg_tables
        WHERE schemaname = 'public'
        AND tablename IN (
            'transactions',
            'predictions',
            'fraud_alerts'
        );
    """)

    assert owners == "fraud_app"

    print("PASS: Application table ownership")

    # TEST 11: Referential integrity

    orphan_predictions = sql("""
        SELECT COUNT(*)
        FROM predictions p
        LEFT JOIN transactions t
            ON p.transaction_id = t.id
        WHERE t.id IS NULL;
    """)

    orphan_alerts = sql("""
        SELECT COUNT(*)
        FROM fraud_alerts a
        LEFT JOIN predictions p
            ON a.prediction_id = p.id
        WHERE p.id IS NULL;
    """)

    assert orphan_predictions == "0"
    assert orphan_alerts == "0"

    print("PASS: Foreign key integrity")

    # TEST 12: Constraint validation

    unvalidated = sql("""
        SELECT COUNT(*)
        FROM pg_constraint c
        JOIN pg_class t
            ON t.oid = c.conrelid
        JOIN pg_namespace n
            ON n.oid = t.relnamespace
        WHERE n.nspname = 'public'
        AND t.relname IN (
            'transactions',
            'predictions',
            'fraud_alerts'
        )
        AND NOT c.convalidated;
    """)

    assert unvalidated == "0"

    print("PASS: Database constraints validated")

    # TEST 13: Persistence snapshots

    before = (
        BASE_DIR
        / "reports/docker/persistence_before.txt"
    ).read_text().strip()

    after = (
        BASE_DIR
        / "reports/docker/persistence_after.txt"
    ).read_text().strip()

    assert before == after

    print("PASS: Persistence snapshots match")

    # TEST 14: Current contents unchanged

    assert fingerprint() == after

    print("PASS: Current database fingerprint")

    # TEST 15: Persistent API health

    health = get(
        PERSISTENT_URL,
        "/health"
    )

    assert health["status"] == "healthy"
    assert health["model_loaded"] is True
    assert health["database_connected"] is True

    print("PASS: Persistent API health")

    # TEST 16: Model identity

    assert get(
        PERSISTENT_URL,
        "/model/info"
    ) == get(
        ORIGINAL_URL,
        "/model/info"
    )

    print("PASS: Model configuration consistency")

    # TEST 17: API database identity

    identity = execute([
        "docker", "exec",
        API_CONTAINER,
        "python", "-c",
        (
            "from database.connection import engine; "
            "from sqlalchemy import text; "
            "c = engine.connect(); "
            "print(c.execute(text("
            "'SELECT current_database(), current_user'"
            ")).one()); "
            "c.close()"
        )
    ])

    assert identity.splitlines()[-1] == (
        "('fraud_detection', 'fraud_app')"
    )

    print("PASS: API uses persistent database role")

    # TEST 18: API and database counts agree

    summary = get(
        PERSISTENT_URL,
        "/analytics/summary"
    )

    for table, field in [
        ("transactions", "total_transactions"),
        ("predictions", "total_predictions")
    ]:

        count = int(
            sql(f"SELECT COUNT(*) FROM {table}")
        )

        assert summary[field] == count

    print("PASS: API analytics and database consistency")

    print("\nMIGRATION SUMMARY")
    print("=" * 65)

    print(json.dumps(summary, indent=2))

    print("\nALL 18 POSTGRESQL MIGRATION TESTS PASSED")


if __name__ == "__main__":
    main()
