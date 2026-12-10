from io import BytesIO

import pandas as pd

from dashboard.api_client import APIError

from dashboard.components.csv_validator import (
    load_csv,
    validate_dataset,
    CSVValidationError
)

from dashboard.components.batch_processor import (
    process_batches,
    build_results_dataframe
)

from src.config import DATA_DIR


class FakeUpload(BytesIO):

    @property
    def size(self):

        return len(self.getvalue())


class MockClient:

    def __init__(self, fail_on=None):

        self.calls = 0

        self.fail_on = fail_on

    def predict_batch(self, records):

        self.calls += 1

        if self.calls == self.fail_on:

            raise APIError(
                "Simulated connection failure"
            )

        return {
            "total_transactions": len(records),

            "predictions": [
                {
                    "fraud_probability": 0.01,

                    "is_fraud": 0,

                    "prediction": "Legitimate",

                    "threshold": 0.0215,

                    "model": "Test Model",

                    "model_version": "test"
                }
                for _ in records
            ]
        }


def main():

    print("\nBATCH DASHBOARD TESTS")
    print("=" * 60)

    path = (
        DATA_DIR
        / "samples"
        / "batch_test.csv"
    )

    upload = FakeUpload(
        path.read_bytes()
    )

    df = load_csv(upload)

    assert len(df) == 200

    print("PASS: CSV loading")

    validation = validate_dataset(df)

    assert validation["valid"]

    assert len(validation["records"]) == 200

    print("PASS: Valid transaction schema")

    # Missing required column

    try:

        validate_dataset(
            df.drop(columns=["amount_usd"])
        )

    except CSVValidationError:

        print("PASS: Missing column rejected")

    else:

        raise AssertionError(
            "Missing column accepted"
        )

    # Missing value

    invalid = df.copy()

    invalid.loc[0, "amount_usd"] = float("nan")

    try:

        validate_dataset(invalid)

    except CSVValidationError:

        print("PASS: Missing value rejected")

    else:

        raise AssertionError(
            "Missing value accepted"
        )

    # Invalid numerical value

    invalid = df.copy()

    invalid.loc[0, "amount_usd"] = -100

    result = validate_dataset(invalid)

    assert not result["valid"]

    assert result["invalid_rows"] == 1

    print("PASS: Negative amount rejected")

    # Invalid category

    invalid = df.copy()

    invalid.loc[0, "card_type"] = "Invalid"

    result = validate_dataset(invalid)

    assert not result["valid"]

    print("PASS: Invalid category rejected")

    # Extra columns

    extra = df.copy()

    extra["unused_column"] = 100

    result = validate_dataset(extra)

    assert result["valid"]

    assert "unused_column" in result[
        "extra_columns"
    ]

    print("PASS: Extra columns excluded")

    # Successful chunking

    client = MockClient()

    result = process_batches(
        client,
        validation["records"],
        batch_size=75
    )

    assert result["complete"]

    assert result["processed"] == 200

    assert client.calls == 3

    print("PASS: Batch chunking")

    # Output alignment

    output = build_results_dataframe(
        df,
        result["predictions"]
    )

    assert len(output) == len(df)

    assert output["id"].tolist() == (
        df["id"].tolist()
    )

    assert output["source_row"].tolist() == (
        list(range(1, 201))
    )

    print("PASS: Prediction ID alignment")

    # Partial failure

    client = MockClient(
        fail_on=2
    )

    result = process_batches(
        client,
        validation["records"],
        batch_size=75
    )

    assert not result["complete"]

    assert result["processed"] == 75

    assert client.calls == 2

    assert result["failed_batch_start"] == 76

    print("PASS: Partial failure handling")

    print("\nALL 10 BATCH DASHBOARD TESTS PASSED")


if __name__ == "__main__":
    main()
