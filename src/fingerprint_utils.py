import re
import difflib


NORMALIZABLE_CONSTRAINTS = {
    "ck_fraud_alert_status",
    "ck_fraud_alert_review"
}


# Match an array of VARCHAR constants
# followed by a complete TEXT[] cast.

ARRAY_CAST_PATTERN = re.compile(
    r"\(ARRAY\[("
    r"'[A-Z_]+'::character varying"
    r"(?:, '[A-Z_]+'::character varying)*"
    r")\]\)::text\[\]"
)


VALUE_PATTERN = re.compile(
    r"'([A-Z_]+)'::character varying"
)


def normalize_array_cast(match):

    values = VALUE_PATTERN.findall(
        match.group(1)
    )

    elements = [
        f"('{value}'::character varying)::text"
        for value in values
    ]

    return "ARRAY[" + ", ".join(elements) + "]"


def normalize_fingerprint(content):

    normalized = []

    for line in content.strip().splitlines():

        parts = line.split("|", 4)

        if (
            len(parts) == 5
            and parts[0] == "CONSTRAINT"
            and parts[1] == "fraud_alerts"
            and parts[2] in NORMALIZABLE_CONSTRAINTS
            and parts[3] == "c"
        ):

            line = ARRAY_CAST_PATTERN.sub(
                normalize_array_cast,
                line
            )

        normalized.append(line)

    return "\n".join(normalized)


def assert_fingerprints_equal(
    source,
    restored
):

    original = normalize_fingerprint(source)

    migrated = normalize_fingerprint(restored)

    if original != migrated:

        difference = "\n".join(
            difflib.unified_diff(
                original.splitlines(),
                migrated.splitlines(),
                fromfile="source",
                tofile="restored",
                lineterm=""
            )
        )

        raise AssertionError(
            "Database fingerprints differ:\n"
            + difference
        )

    return True
