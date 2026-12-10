import json
import subprocess

from pathlib import Path

import requests

from src.mlflow_inventory import build_inventory
from tests.mlflow_migration_test import canonical


BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = BASE_DIR / "reports/docker/compose"

API_URL = "http://127.0.0.1:8003"

DASHBOARD_URL = "http://127.0.0.1:8503"

MLFLOW_URL = "http://127.0.0.1:5001"


def command(*args, input_data=None):

    result = subprocess.run(
        args,
        cwd=BASE_DIR,
        input=input_data,
        capture_output=True,
        text=True,
        check=True,
        timeout=180
    )

    return result.stdout.strip()


def compose(*args, input_data=None):

    return command(
        "docker", "compose",
        *args,
        input_data=input_data
    )


def get(url, endpoint):

    response = requests.get(
        url + endpoint,
        timeout=30
    )

    response.raise_for_status()

    return response.json()


def inspect_service(service):

    container_id = compose(
        "ps", "-q", service
    )

    assert container_id

    return json.loads(
        command(
            "docker",
            "inspect",
            container_id
        )
    )[0]


def load_json(filename):

    return json.loads(
        (REPORT_DIR / filename).read_text()
    )


def main():

    print("\nDOCKER COMPOSE INTEGRATION TESTS")
    print("=" * 65)

    # TEST 1: Compose configuration

    compose("config", "--quiet")

    print("PASS: Compose configuration valid")

    # TEST 2: Required services

    services = set(
        compose(
            "config", "--services"
        ).splitlines()
    )

    assert services == {
        "db", "api",
        "dashboard", "mlflow"
    }

    print("PASS: All four services defined")

    # TEST 3: Service health

    containers = {
        name: inspect_service(name)
        for name in services
    }

    for name, container in containers.items():

        assert container["State"]["Running"], name

        assert (
            container["State"]
            ["Health"]["Status"]
            == "healthy"
        ), name

    print("PASS: All four services healthy")

    # TEST 4: Common network

    for name, container in containers.items():

        networks = container[
            "NetworkSettings"
        ]["Networks"]

        assert (
            "fraud-persistent-network"
            in networks
        ), name

    print("PASS: Shared network configuration")

    # TEST 5: PostgreSQL persistent volume

    mounts = containers["db"]["Mounts"]

    assert any(
        mount["Name"] == "fraud-postgres-data"
        and mount["Destination"] ==
            "/var/lib/postgresql"
        and mount["RW"]
        for mount in mounts
        if mount["Type"] == "volume"
    )

    print("PASS: Existing PostgreSQL volume reused")

    # TEST 6: MLflow persistent volumes

    mounts = {
        (
            mount["Name"],
            mount["Destination"]
        )
        for mount in containers["mlflow"]["Mounts"]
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

    print("PASS: Existing MLflow volumes reused")

    # TEST 7: Exclusive access to persistent storage

    for volume, service in [
        ("fraud-postgres-data", "db"),
        ("fraud-mlflow-db", "mlflow"),
        ("fraud-mlflow-artifacts", "mlflow")
    ]:

        running = command(
            "docker", "ps",
            "--filter", f"volume={volume}",
            "--format", "{{.Names}}"
        ).splitlines()

        expected = containers[service]["Name"].lstrip("/")

        assert running == [expected], (
            volume, running
        )

    print("PASS: Exclusive persistent volume access")

    # TEST 8: Non-root applications

    for name in [
        "api", "dashboard", "mlflow"
    ]:

        uid = compose(
            "exec", "-T",
            name,
            "id", "-u"
        )

        assert uid != "0", name

    print("PASS: Application services run as non-root")

    # TEST 9: Read-only model artifacts

    api_mounts = {
        mount["Destination"]: mount
        for mount in containers["api"]["Mounts"]
    }

    for path in [
        "/app/models/final_fraud_model.joblib",
        "/app/data/monitoring/reference_distribution.joblib"
    ]:

        assert api_mounts[path]["RW"] is False

    print("PASS: Model artifacts are read-only")

    # TEST 10: No published database port

    bindings = (
        containers["db"]["HostConfig"]["PortBindings"]
        or {}
    )

    assert not bindings

    print("PASS: PostgreSQL is not published to host")

    # TEST 11: Local-only application ports

    for service, internal, external in [
        ("api", "8001/tcp", "8003"),
        ("dashboard", "8501/tcp", "8503"),
        ("mlflow", "5000/tcp", "5001")
    ]:

        bindings = containers[service][
            "HostConfig"
        ]["PortBindings"]

        assert bindings[internal] == [{
            "HostIp": "127.0.0.1",
            "HostPort": external
        }]

    print("PASS: Applications bound to localhost")

    # TEST 12: Dashboard API configuration

    api_url = compose(
        "exec", "-T",
        "dashboard",
        "python", "-c",
        (
            "from dashboard.config import API_BASE_URL; "
            "print(API_BASE_URL)"
        )
    )

    assert api_url == "http://api:8001"

    print("PASS: Dashboard API service discovery")

    # TEST 13: Actual database connection

    identity = compose(
        "exec", "-T",
        "api", "python", "-c",
        (
            "from database.connection import engine; "
            "from sqlalchemy import text; "
            "c = engine.connect(); "
            "print(c.execute(text("
            "'SELECT current_database(), current_user'"
            ")).one()); "
            "c.close()"
        )
    )

    assert identity.splitlines()[-1] == (
        "('fraud_detection', 'fraud_app')"
    )

    print("PASS: API database connection")

    # TEST 14: PostgreSQL fingerprint

    fingerprint_sql = (
        BASE_DIR
        / "docker/postgres/fingerprint.sql"
    ).read_text()

    fingerprint = compose(
        "exec", "-T", "db",
        "psql", "-X", "-qAt",
        "-v", "ON_ERROR_STOP=1",
        "-U", "fraud_admin",
        "-d", "fraud_detection",
        input_data=fingerprint_sql
    )

    assert fingerprint == (
        REPORT_DIR / "postgres_before.txt"
    ).read_text().strip()

    print("PASS: PostgreSQL contents preserved")

    # TEST 15: API model and analytics parity

    snapshot = load_json("api_before.json")

    for endpoint in [
        "/model/info",
        "/analytics/summary"
    ]:

        assert get(
            API_URL, endpoint
        ) == snapshot[endpoint], endpoint

    health = get(API_URL, "/health")

    assert health["model_loaded"] is True

    assert health["database_connected"] is True

    print("PASS: API data and model configuration preserved")

    # TEST 16: Dashboard HTTP health

    response = requests.get(
        DASHBOARD_URL + "/_stcore/health",
        timeout=15
    )

    response.raise_for_status()

    assert response.text.strip().lower() == "ok"

    print("PASS: Streamlit HTTP health")

    # TEST 17: MLflow HTTP health

    response = requests.get(
        MLFLOW_URL + "/health",
        timeout=15
    )

    response.raise_for_status()

    print("PASS: MLflow HTTP health")

    # TEST 18: MLflow metadata

    before = load_json("mlflow_before.json")

    after = build_inventory(MLFLOW_URL)

    assert canonical(before) == canonical(after)

    print("PASS: MLflow metadata and registry preserved")

    # TEST 19: MLflow artifacts

    manifest_script = (
        BASE_DIR
        / "tests/compose_artifact_manifest.py"
    ).read_text()

    manifest = json.loads(
        compose(
            "exec", "-T",
            "mlflow", "python", "-",
            input_data=manifest_script
        )
    )

    assert manifest == load_json(
        "artifacts_before.json"
    )

    print("PASS: MLflow artifact integrity")

    # TEST 20: Model artifact hashes

    command(
        "sha256sum", "-c",
        str(REPORT_DIR / "model_hashes.txt")
    )

    print("PASS: Production model artifacts unchanged")

    print("\nALL 20 DOCKER COMPOSE TESTS PASSED")


if __name__ == "__main__":

    main()
