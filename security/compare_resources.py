import json

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = BASE_DIR / "reports/security"


def load(label):

    return json.loads(
        (
            REPORT_DIR
            / f"resources_{label}.json"
        ).read_text()
    )["summary"]


def main():

    before = load("before")

    after = load("after")

    assert set(before) == set(after)

    total_before = 0

    total_after = 0

    print("\nRESOURCE OPTIMIZATION COMPARISON")
    print("=" * 75)

    print(
        f"{'Container':28s}"
        f"{'Before MiB':>12s}"
        f"{'After MiB':>12s}"
        f"{'Saved %':>12s}"
    )

    print("-" * 75)

    for name in before:

        old = before[name][
            "average_memory_mib"
        ]

        new = after[name][
            "average_memory_mib"
        ]

        saved = (
            (old - new) / old * 100
            if old else 0
        )

        total_before += old

        total_after += new

        print(
            f"{name:28s}"
            f"{old:12.2f}"
            f"{new:12.2f}"
            f"{saved:11.2f}%"
        )

    reduction = (
        (total_before - total_after)
        / total_before * 100
        if total_before else 0
    )

    print("-" * 75)

    print(
        "Total before:",
        round(total_before, 2),
        "MiB"
    )

    print(
        "Total after:",
        round(total_after, 2),
        "MiB"
    )

    print(
        "Memory saved:",
        round(
            total_before - total_after, 2
        ),
        "MiB"
    )

    print(
        "Reduction:",
        round(reduction, 2),
        "%"
    )


if __name__ == "__main__":
    main()
