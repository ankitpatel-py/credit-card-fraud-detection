import argparse
import json
import os
import subprocess

from datetime import datetime, timezone
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = BASE_DIR / "reports/security"

SERVICES = [
    "db",
    "api",
    "dashboard",
    "mlflow"
]

APPLICATION_SERVICES = {
    "api",
    "dashboard",
    "mlflow"
}

EXPECTED_PORTS = {
    "api": ("8001/tcp", "8003"),
    "dashboard": ("8501/tcp", "8503"),
    "mlflow": ("5000/tcp", "5001")
}


def execute(*args):

    result = subprocess.run(
        args,
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
        timeout=60,
        check=True
    )

    return result.stdout.strip()


def inspect_service(service):

    container_id = execute(
        "docker", "compose",
        "ps", "-q", service
    )

    if not container_id:

        raise RuntimeError(
            f"Service not running: {service}"
        )

    return json.loads(
        execute(
            "docker", "inspect",
            container_id
        )
    )[0]


def audit_service(service):

    container = inspect_service(service)

    host = container["HostConfig"]

    state = container["State"]

    config = container["Config"]

    security_options = (
        host.get("SecurityOpt") or []
    )

    mounts = container["Mounts"]

    bindings = (
        host.get("PortBindings") or {}
    )

    uid = int(
        execute(
            "docker", "compose",
            "exec", "-T",
            service, "id", "-u"
        )
    )

    if service == "db":

        # PostgreSQL's entrypoint can run as root
        # before switching to the postgres user.
        # Inspect the main process separately.

        pid1_status = execute(
            "docker", "compose",
            "exec", "-T",
            service, "cat",
            "/proc/1/status"
        )

        uid_line = next(
            line for line in
            pid1_status.splitlines()
            if line.startswith("Uid:")
        )

        main_process_uid = int(
            uid_line.split()[2]
        )

    else:

        main_process_uid = uid

    result = {

        "container_name":
            container["Name"].lstrip("/"),

        "image":
            config["Image"],

        "image_id":
            container["Image"],

        "running":
            state["Running"],

        "health":
            state.get("Health", {}).get(
                "Status", "not-configured"
            ),

        "restart_count":
            container["RestartCount"],

        "oom_killed":
            state.get("OOMKilled", False),

        "configured_user":
            config.get("User", ""),

        "exec_uid":
            uid,

        "main_process_uid":
            main_process_uid,

        "privileged":
            host["Privileged"],

        "cap_add":
            host.get("CapAdd") or [],

        "cap_drop":
            host.get("CapDrop") or [],

        "security_options":
            security_options,

        "apparmor_profile":
            container.get("AppArmorProfile"),

        "read_only_rootfs":
            host.get("ReadonlyRootfs", False),

        "network_mode":
            host.get("NetworkMode"),

        "pid_mode":
            host.get("PidMode"),

        "ipc_mode":
            host.get("IpcMode"),

        "published_ports":
            bindings,

        "memory_limit_bytes":
            host.get("Memory", 0),

        "memory_reservation_bytes":
            host.get("MemoryReservation", 0),

        "memory_swap_bytes":
            host.get("MemorySwap", 0),

        "cpu_limit":
            host.get("NanoCpus", 0) / 1e9,

        "pids_limit":
            host.get("PidsLimit"),

        "logging":
            host.get("LogConfig"),

        "mounts": [
            {
                "type": mount["Type"],
                "name": mount.get("Name"),
                "destination":
                    mount["Destination"],
                "read_write": mount["RW"]
            }
            for mount in mounts
        ]
    }

    checks = {}

    checks["healthy"] = (
        result["running"]
        and result["health"] == "healthy"
    )

    checks["not_privileged"] = (
        not result["privileged"]
    )

    checks["non_root_main_process"] = (
        main_process_uid != 0
    )

    checks["no_host_pid_namespace"] = (
        result["pid_mode"] != "host"
    )

    checks["no_host_network"] = (
        result["network_mode"] != "host"
    )

    checks["no_host_ipc"] = (
        result["ipc_mode"] != "host"
    )

    checks["no_docker_socket_mount"] = (
        not any(
            mount.get(
                "Source", ""
            ).endswith("/docker.sock")
            or mount["Destination"].endswith(
                "/docker.sock"
            )
            for mount in mounts
        )
    )

    checks["not_seccomp_unconfined"] = (
        "seccomp=unconfined"
        not in security_options
    )

    if service in APPLICATION_SERVICES:

        checks["all_capabilities_dropped"] = (
            "ALL" in result["cap_drop"]
            and not result["cap_add"]
        )

        checks["no_new_privileges"] = any(
            option in {
                "no-new-privileges:true",
                "no-new-privileges=true",
                "no-new-privileges"
            }
            for option in security_options
        )

        internal, external = (
            EXPECTED_PORTS[service]
        )

        checks["localhost_only"] = (
            bindings == {
                internal: [{
                    "HostIp": "127.0.0.1",
                    "HostPort": external
                }]
            }
        )

    if service == "db":

        checks["no_published_database_port"] = (
            not bindings
        )

    if service == "api":

        model_paths = {
            "/app/models/final_fraud_model.joblib",
            "/app/data/monitoring/reference_distribution.joblib"
        }

        protected_paths = {
            mount["Destination"]
            for mount in mounts
            if not mount["RW"]
        }

        checks["model_artifacts_read_only"] = (
            model_paths.issubset(protected_paths)
        )

    result["checks"] = checks

    return result


def audit_volumes():

    expected = {

        "fraud-postgres-data":
            "fraud-compose-db",

        "fraud-mlflow-db":
            "fraud-compose-mlflow",

        "fraud-mlflow-artifacts":
            "fraud-compose-mlflow"
    }

    results = {}

    for volume, owner in expected.items():

        running = execute(
            "docker", "ps",
            "--filter", f"volume={volume}",
            "--format", "{{.Names}}"
        ).splitlines()

        results[volume] = {

            "running_users": running,

            "expected_user": owner,

            "exclusive_access":
                running == [owner]
        }

    return results


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--label",
        choices=["before", "after"],
        required=True
    )

    args = parser.parse_args()

    os.umask(0o077)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "services": {},

        "volumes": audit_volumes()
    }

    passed = 0

    failed = 0

    print("\nINFRASTRUCTURE SECURITY AUDIT")
    print("=" * 65)

    for service in SERVICES:

        result = audit_service(service)

        report["services"][service] = result

        print(f"\nSERVICE: {service.upper()}")
        print("-" * 45)

        for name, success in (
            result["checks"].items()
        ):

            print(
                "PASS:" if success else "FAIL:",
                name
            )

            passed += int(success)

            failed += int(not success)

        print(
            "Memory limit:",
            result["memory_limit_bytes"]
            or "Unlimited"
        )

        print(
            "PID limit:",
            result["pids_limit"]
        )

        print(
            "Restart count:",
            result["restart_count"]
        )

    print("\nPERSISTENT VOLUME ACCESS")

    for name, result in (
        report["volumes"].items()
    ):

        success = result["exclusive_access"]

        print(
            "PASS:" if success else "FAIL:",
            name
        )

        passed += int(success)

        failed += int(not success)

    report["summary"] = {

        "passed": passed,

        "failed": failed,

        "total": passed + failed
    }

    path = REPORT_DIR / (
        f"infrastructure_{args.label}.json"
    )

    path.write_text(
        json.dumps(
            report,
            indent=2,
            sort_keys=True
        )
    )

    path.chmod(0o600)

    print("\nAUDIT SUMMARY")

    print("Passed:", passed)

    print("Failed:", failed)

    print("Report:", path)

    if failed:

        raise SystemExit(1)


if __name__ == "__main__":
    main()
