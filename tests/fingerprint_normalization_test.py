from pathlib import Path

from src.fingerprint_utils import (
    normalize_fingerprint,
    assert_fingerprints_equal
)


def expect_failure(source, modified, name):

    try:

        assert_fingerprints_equal(
            source,
            modified
        )

    except AssertionError:

        print("PASS:", name)

        return

    raise AssertionError(
        f"Undetected difference: {name}"
    )


def main():

    directory = Path(
        Path(
            "backups/postgresql/latest_backup.txt"
        ).read_text().strip()
    )

    source = (
        directory / "source_before.txt"
    ).read_text()

    restored = (
        directory / "restored_fingerprint.txt"
    ).read_text()

    # TEST 1: Real fingerprint equivalence

    assert_fingerprints_equal(
        source,
        restored
    )

    print("PASS: Equivalent array casts recognized")

    # TEST 2: Normalization is idempotent

    normalized = normalize_fingerprint(source)

    assert normalize_fingerprint(
        normalized
    ) == normalized

    print("PASS: Normalization is idempotent")

    # TEST 3: Changed transaction fingerprint

    lines = restored.splitlines()

    index = next(
        i for i, line in enumerate(lines)
        if line.startswith("transactions|")
    )

    fields = lines[index].split("|")

    fields[3] = "0" * 32

    lines[index] = "|".join(fields)

    expect_failure(
        source,
        "\n".join(lines),
        "Changed transaction contents detected"
    )

    # TEST 4: Invalid constraint status

    modified = restored.replace(
        "'CONFIRMED'",
        "'INVALID_STATUS'",
        1
    )

    assert modified != restored

    expect_failure(
        source,
        modified,
        "Changed constraint logic detected"
    )

    # TEST 5: Missing constraint

    modified = "\n".join(
        line
        for line in restored.splitlines()
        if not line.startswith(
            "CONSTRAINT|fraud_alerts|"
            "ck_fraud_alert_status|"
        )
    )

    expect_failure(
        source,
        modified,
        "Missing constraint detected"
    )

    # TEST 6: Changed sequence state

    lines = restored.splitlines()

    index = next(
        i for i, line in enumerate(lines)
        if line.startswith(
            "SEQUENCE_STATE|transactions|"
        )
    )

    fields = lines[index].split("|")

    fields[2] = str(int(fields[2]) + 1)

    lines[index] = "|".join(fields)

    expect_failure(
        source,
        "\n".join(lines),
        "Changed sequence state detected"
    )

    # TEST 7: Changed validation status

    lines = restored.splitlines()

    index = next(
        i for i, line in enumerate(lines)
        if line.startswith(
            "CONSTRAINT|fraud_alerts|"
            "ck_fraud_alert_status|"
        )
    )

    assert lines[index].endswith("|t")

    lines[index] = lines[index][:-1] + "f"

    expect_failure(
        source,
        "\n".join(lines),
        "Changed constraint validation detected"
    )

    print(
        "\nALL 7 FINGERPRINT NORMALIZATION TESTS PASSED"
    )


if __name__ == "__main__":

    main()
