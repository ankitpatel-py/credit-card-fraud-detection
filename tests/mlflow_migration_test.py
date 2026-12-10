import json
import math
import subprocess

from pathlib import Path

import requests

from src.mlflow_inventory import (
    build_inventory,
    summarize_inventory
)

from src.mlflow_backup import (
    sha256,
    artifact_manifest,
    verify_sqlite
)


BASE_DIR = Path(__file__).resolve().parents[1]

URL = "http://127.0.0.1:5001"

CONTAINER = "fraud-mlflow-persistent"


def canonical(value):

    if isinstance(value, float):

        if math.isnan(value):
            return {"__float__": "NaN"}

        if math.isinf(value):
            return {"__float__": str(value)}

    if isinstance(value, dict):

        return {
            key: canonical(item)
            for key, item in value.items()
        }

    if isinstance(value, list):

        return [
            canonical(item)
            for item in value
        ]

    return value


def docker_command(*args):

    result = subprocess.run(
        ["docker", *args],
        capture_output=True,
        text=True,
        check=True,
        timeout=180
    )

    return result.stdout.strip()


def main():

    backup = BASE_DIR / (
        BASE_DIR
        / "backups/mlflow/latest_backup.txt"
    ).read_text().strip()

    manifest = json.loads(
        (backup / "manifest.json").read_text()
    )

    print("\nMLFLOW MIGRATION VERIFICATION")
    print("=" * 65)

    # TEST 1: Database backup integrity

    assert sha256(
        backup / "mlflow.db"
    ) == manifest["database_sha256"]

    verify_sqlite(backup / "mlflow.db")

    print("PASS: SQLite backup integrity")

    # TEST 2: Artifact backup integrity

    assert artifact_manifest(
        backup / "artifacts"
    ) == manifest["artifacts"]

    print("PASS: Artifact backup integrity")

    # TEST 3: Inventory integrity

    assert sha256(
        backup / "source_inventory.json"
    ) == manifest["inventory_sha256"]

    print("PASS: Source inventory integrity")

    # TEST 4: MLflow server health

    response = requests.get(
        URL + "/health",
        timeout=15
    )

    response.raise_for_status()

    print("PASS: Containerized MLflow health")

    # TEST 5: Non-root runtime

    uid = docker_command(
        "exec",
        CONTAINER,
        "id", "-u"
    )

    assert uid == "10001"

    print("PASS: Non-root runtime")

    # TEST 6: Persistent volume mounts

    container = json.loads(
        docker_command(
            "inspect",
            CONTAINER
        )
    )[0]

    mounts = {
        (
            mount["Name"],
            mount["Destination"]
        )
        for mount in container["Mounts"]
        if mount["Type"] == "volume"
    }

    assert (
        "fraud-mlflow-db",
        "/mlflow/db"
    ) in mounts

    assert (
        "fraud-mlflow-artifacts",
        "/mlflow/artifacts"
    ) in mounts

    print("PASS: Persistent volume configuration")

    # TEST 7: Local-only port binding

    ports = container[
        "HostConfig"
    ]["PortBindings"]

    bindings = ports["5000/tcp"]

    assert bindings == [{
        "HostIp": "127.0.0.1",
        "HostPort": "5001"
    }]

    print("PASS: Local-only server binding")

    source = json.loads(
        (
            backup / "source_inventory.json"
        ).read_text()
    )

    restored = build_inventory(URL)

    # TEST 8: Experiments

    assert source["experiments"] == (
        restored["experiments"]
    )

    print("PASS: Experiment metadata preserved")

    # TEST 9: Runs and complete metric history

    assert canonical(
        source["runs"]
    ) == canonical(
        restored["runs"]
    )

    print("PASS: Runs and metric history preserved")

    # TEST 10: Registered models and aliases

    assert source["registered_models"] == (
        restored["registered_models"]
    )

    print("PASS: Registered models and aliases preserved")

    # TEST 11: Model versions

    assert source["model_versions"] == (
        restored["model_versions"]
    )

    print("PASS: Registered model versions preserved")

    print("\nMIGRATED MLFLOW INVENTORY")
    print("=" * 65)

    summarize_inventory(restored)

    for name, model in (
        restored["registered_models"].items()
    ):

        print(
            "Model:", name,
            "| Aliases:", model["aliases"]
        )

    print("\nALL 11 MLFLOW MIGRATION TESTS PASSED")


if __name__ == "__main__":

    main()
