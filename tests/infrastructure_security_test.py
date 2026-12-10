import subprocess

from pathlib import Path

from security.infrastructure_audit import (
    audit_service,
    audit_volumes
)


BASE_DIR = Path(__file__).resolve().parents[1]


def execute(*args):

    return subprocess.run(
        args,
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
        timeout=60,
        check=True
    ).stdout.strip()


def main():

    print("\nINFRASTRUCTURE SECURITY TESTS")
    print("=" * 65)

    services = {

        name: audit_service(name)

        for name in [
            "api",
            "dashboard",
            "db",
            "mlflow"
        ]
    }

    # TEST 1: Healthy services

    assert all(
        item["checks"]["healthy"]
        for item in services.values()
    )

    print("PASS: All services healthy")

    # TEST 2: No privileged containers

    assert all(
        not item["privileged"]
        for item in services.values()
    )

    print("PASS: No privileged containers")

    # TEST 3: Non-root main processes

    assert all(
        item["main_process_uid"] != 0
        for item in services.values()
    )

    print("PASS: Non-root service processes")

    # TEST 4: Dropped application capabilities

    for name in [
        "api", "dashboard", "mlflow"
    ]:

        assert services[name]["checks"][
            "all_capabilities_dropped"
        ]

    print("PASS: Application capabilities dropped")

    # TEST 5: No new privileges

    for name in [
        "api", "dashboard", "mlflow"
    ]:

        assert services[name]["checks"][
            "no_new_privileges"
        ]

    print("PASS: No-new-privileges enabled")

    # TEST 6: No Docker socket mount

    assert all(
        item["checks"][
            "no_docker_socket_mount"
        ]
        for item in services.values()
    )

    print("PASS: Docker socket not mounted")

    # TEST 7: Localhost binding

    for name in [
        "api", "dashboard", "mlflow"
    ]:

        assert services[name]["checks"][
            "localhost_only"
        ]

    print("PASS: Application ports are local-only")

    # TEST 8: Private database

    assert services["db"]["checks"][
        "no_published_database_port"
    ]

    print("PASS: PostgreSQL port not published")

    # TEST 9: Read-only model artifacts

    assert services["api"]["checks"][
        "model_artifacts_read_only"
    ]

    print("PASS: Model artifacts protected")

    # TEST 10: Exclusive volume access

    assert all(
        volume["exclusive_access"]
        for volume in audit_volumes().values()
    )

    print("PASS: Exclusive persistent volume access")

    # TEST 11: MLflow background job optimization

    result = execute(
        "docker", "compose",
        "exec", "-T",
        "mlflow", "python", "-c",
        (
            "from mlflow.environment_variables "
            "import MLFLOW_SERVER_ENABLE_JOB_EXECUTION; "
            "assert not "
            "MLFLOW_SERVER_ENABLE_JOB_EXECUTION.get(); "
            "print('disabled')"
        )
    )

    assert result.splitlines()[-1] == "disabled"

    print("PASS: Unused MLflow job execution disabled")

    # TEST 12: Secret file permissions

    for filename in [

        "docker/local/postgres.persistent.env",

        "docker/local/api.persistent.env"
    ]:

        path = BASE_DIR / filename

        assert path.is_file()

        assert (
            path.stat().st_mode & 0o777
        ) == 0o600

        execute(
            "git", "check-ignore",
            filename
        )

    print("PASS: Credential files protected")

    # TEST 13: Model artifact integrity

    execute(
        "sha256sum", "-c",
        "reports/docker/compose/model_hashes.txt"
    )

    print("PASS: Production model hashes unchanged")

    # TEST 14: No recorded OOM termination

    assert all(
        not item["oom_killed"]
        for item in services.values()
    )

    print("PASS: No current OOM-killed state")

    # TEST 15: Host namespace isolation

    for service in services.values():

        assert service["checks"][
            "no_host_pid_namespace"
        ]

        assert service["checks"][
            "no_host_network"
        ]

        assert service["checks"][
            "no_host_ipc"
        ]

    print("PASS: Host namespace isolation")

    print(
        "\nALL 15 INFRASTRUCTURE SECURITY TESTS PASSED"
    )


if __name__ == "__main__":
    main()
