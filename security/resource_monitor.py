import argparse
import json
import os
import re
import statistics
import subprocess
import time

from datetime import datetime, timezone
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = BASE_DIR / "reports/security"

CONTAINERS = [

    "fraud-compose-api",

    "fraud-compose-dashboard",

    "fraud-compose-db",

    "fraud-compose-mlflow"
]


def execute(*args):

    result = subprocess.run(
        args,
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
        check=True,
        timeout=60
    )

    return result.stdout.strip()


def to_mib(value):

    match = re.fullmatch(
        r"([\d.]+)\s*([A-Za-z]+)",
        value.strip()
    )

    if not match:

        raise ValueError(
            f"Invalid memory value: {value}"
        )

    number = float(match.group(1))

    unit = match.group(2)

    units = {

        "B": 1 / 1024**2,

        "kB": 1000 / 1024**2,

        "KB": 1000 / 1024**2,

        "KiB": 1 / 1024,

        "MB": 1000**2 / 1024**2,

        "MiB": 1,

        "GB": 1000**3 / 1024**2,

        "GiB": 1024,

        "TB": 1000**4 / 1024**2,

        "TiB": 1024**2
    }

    return number * units[unit]


def sample_resources():

    output = execute(
        "docker", "stats",
        "--no-stream",
        "--format", "{{json .}}",
        *CONTAINERS
    )

    measurements = {}

    for line in output.splitlines():

        item = json.loads(line)

        memory, limit = (
            item["MemUsage"].split("/")
        )

        measurements[item["Name"]] = {

            "cpu_percent": float(
                item["CPUPerc"].rstrip("%")
            ),

            "memory_mib": to_mib(memory),

            "memory_limit_mib":
                to_mib(limit),

            "memory_percent": float(
                item["MemPerc"].rstrip("%")
            ),

            "pids": int(item["PIDs"])
        }

    assert set(measurements) == set(
        CONTAINERS
    )

    return measurements


def summarize(samples):

    summary = {}

    for container in CONTAINERS:

        measurements = [
            sample["containers"][container]
            for sample in samples
        ]

        memory = [
            item["memory_mib"]
            for item in measurements
        ]

        cpu = [
            item["cpu_percent"]
            for item in measurements
        ]

        pids = [
            item["pids"]
            for item in measurements
        ]

        summary[container] = {

            "average_memory_mib": round(
                statistics.mean(memory), 2
            ),

            "peak_memory_mib": round(
                max(memory), 2
            ),

            "average_cpu_percent": round(
                statistics.mean(cpu), 2
            ),

            "peak_cpu_percent": round(
                max(cpu), 2
            ),

            "peak_pids": max(pids)
        }

    return summary


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--label",
        choices=["before", "after"],
        required=True
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=10
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=2
    )

    args = parser.parse_args()

    if args.samples < 1 or args.interval < 0:

        parser.error(
            "Invalid sampling configuration"
        )

    os.umask(0o077)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    samples = []

    print("\nDOCKER RESOURCE MONITOR")
    print("=" * 65)

    for index in range(args.samples):

        measurements = sample_resources()

        samples.append({

            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

            "containers": measurements
        })

        total = sum(
            item["memory_mib"]
            for item in measurements.values()
        )

        print(
            f"Sample {index + 1:02d} | "
            f"Total RAM: {total:.2f} MiB"
        )

        if index + 1 < args.samples:

            time.sleep(args.interval)

    summary = summarize(samples)

    report = {

        "sample_count": args.samples,

        "interval_seconds": args.interval,

        "summary": summary,

        "samples": samples
    }

    path = REPORT_DIR / (
        f"resources_{args.label}.json"
    )

    path.write_text(
        json.dumps(report, indent=2)
    )

    print("\nRESOURCE SUMMARY")
    print("=" * 65)

    for container, result in summary.items():

        print(f"\n{container}")

        for key, value in result.items():

            print(f"{key}: {value}")

    print("\nReport:", path)


if __name__ == "__main__":
    main()
