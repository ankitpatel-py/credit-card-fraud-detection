import json
import subprocess

import requests

from src.config import BASE_DIR


DASHBOARD_CONTAINER = "fraud-dashboard-test"

API_CONTAINER = "fraud-api-test"

NETWORK = "fraud-api-test-network"

DASHBOARD_URL = "http://127.0.0.1:8502"

API_URL = "http://127.0.0.1:8002"

INTERNAL_API_URL = "http://fraud-api-test:8001"


def execute(command):

    result = subprocess.run(
        command,
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
        timeout=120
    )

    if result.returncode != 0:

        raise RuntimeError(
            result.stdout + "\n" + result.stderr
        )

    return result.stdout.strip()


def container_python(script):

    return execute([
        "docker",
        "exec",
        DASHBOARD_CONTAINER,
        "python",
        "-c",
        script
    ])


def inspect_container(name):

    output = execute([
        "docker",
        "inspect",
        name
    ])

    return json.loads(output)[0]


def get_json(url):

    response = requests.get(
        url,
        timeout=30
    )

    response.raise_for_status()

    return response.json()


def main():

    print("\nDOCKER DASHBOARD VERIFICATION")
    print("=" * 65)

    # TEST 1: Dashboard running

    dashboard = inspect_container(
        DASHBOARD_CONTAINER
    )

    assert dashboard["State"]["Running"]

    print("PASS: Dashboard container running")

    # TEST 2: Docker health check

    assert dashboard["State"]["Health"][
        "Status"
    ] == "healthy"

    print("PASS: Docker dashboard health")

    # TEST 3: Streamlit HTTP health

    response = requests.get(
        DASHBOARD_URL + "/_stcore/health",
        timeout=10
    )

    response.raise_for_status()

    assert response.text.strip().lower() == "ok"

    print("PASS: Streamlit HTTP health")

    # TEST 4: Browser entry point

    response = requests.get(
        DASHBOARD_URL,
        timeout=10
    )

    response.raise_for_status()

    assert "text/html" in (
        response.headers.get("Content-Type", "")
    )

    print("PASS: Dashboard browser entry point")

    # TEST 5: Non-root execution

    uid = container_python(
        "import os; print(os.getuid())"
    )

    assert int(uid) != 0

    print("PASS: Non-root dashboard user")

    # TEST 6: Correct private network

    api = inspect_container(API_CONTAINER)

    assert NETWORK in dashboard[
        "NetworkSettings"
    ]["Networks"]

    assert NETWORK in api[
        "NetworkSettings"
    ]["Networks"]

    print("PASS: Shared Docker network")

    # TEST 7: Localhost-only port publishing

    bindings = dashboard[
        "NetworkSettings"
    ]["Ports"]["8501/tcp"]

    assert len(bindings) == 1

    assert bindings[0]["HostIp"] == (
        "127.0.0.1"
    )

    assert bindings[0]["HostPort"] == "8502"

    print("PASS: Localhost port binding")

    # TEST 8: Environment configuration

    configured_url = container_python(
        "from dashboard.config import API_BASE_URL; "
        "print(API_BASE_URL)"
    )

    assert configured_url == INTERNAL_API_URL

    print("PASS: Internal API URL configuration")

    # TEST 9: Docker DNS resolution

    resolved = container_python(
        "import socket; "
        "print(socket.gethostbyname('fraud-api-test'))"
    )

    expected_ip = api[
        "NetworkSettings"
    ]["Networks"][NETWORK]["IPAddress"]

    assert resolved == expected_ip

    print("PASS: Docker DNS resolution")

    # TEST 10: Internal API health

    output = container_python("""
import json
from dashboard.api_client import FraudAPIClient

client = FraudAPIClient()

print(json.dumps(client.health()))
""")

    health = json.loads(output.splitlines()[-1])

    assert health["status"] == "healthy"

    assert health["model_loaded"] is True

    assert health["database_connected"] is True

    print("PASS: Dashboard API client health")

    # TEST 11: Model information

    output = container_python("""
import json
from dashboard.api_client import FraudAPIClient

print(json.dumps(FraudAPIClient().model_info()))
""")

    internal_model = json.loads(
        output.splitlines()[-1]
    )

    external_model = get_json(
        API_URL + "/model/info"
    )

    assert internal_model == external_model

    print("PASS: Model information consistency")

    # TEST 12: Analytics consistency

    before = get_json(
        API_URL + "/analytics/summary"
    )

    output = container_python("""
import json
from dashboard.api_client import FraudAPIClient

print(json.dumps(
    FraudAPIClient().analytics_summary()
))
""")

    internal_summary = json.loads(
        output.splitlines()[-1]
    )

    assert internal_summary == before

    print("PASS: Dashboard analytics consistency")

    # TEST 13: Required dashboard views

    container_python("""
import importlib

modules = [
    "dashboard.views.overview",
    "dashboard.views.live_prediction",
    "dashboard.views.batch_prediction",
    "dashboard.views.transaction_history",
    "dashboard.views.fraud_investigation",
    "dashboard.views.risk_analytics",
    "dashboard.views.model_monitoring",
    "dashboard.views.model_information"
]

for name in modules:
    module = importlib.import_module(name)
    assert callable(module.render), name

print("All eight views imported")
""")

    print("PASS: All eight dashboard views available")

    # TEST 14: Sensitive artifacts excluded

    container_python("""
from pathlib import Path
import os

excluded = [
    "/app/.env",
    "/app/fraud_env",
    "/app/tracking",
    "/app/data/train.csv",
    "/app/data/test.csv",
    "/app/models/final_fraud_model.joblib",
    "/app/data/monitoring/reference_distribution.joblib",
    "/app/docker/local"
]

for filename in excluded:
    assert not Path(filename).exists(), filename

assert "DB_PASSWORD" not in os.environ

print("Sensitive runtime files excluded")
""")

    print("PASS: Sensitive artifacts excluded")

    # TEST 15: Read-only operations

    after = get_json(
        API_URL + "/analytics/summary"
    )

    assert before == after

    print("PASS: Read-only checks preserve test statistics")

    print("\n" + "=" * 65)

    print("ALL 15 DOCKER DASHBOARD TESTS PASSED")

    print("=" * 65)


if __name__ == "__main__":
    main()
