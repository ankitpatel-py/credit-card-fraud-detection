import pandas as pd

from io import BytesIO

from dashboard.components.pagination import (
    calculate_offset
)

from dashboard.components.history_utils import (
    prepare_transactions,
    prepare_predictions,
    sort_records,
    export_csv
)


def main():

    print("\nHISTORY DASHBOARD TESTS")
    print("=" * 60)

    transactions = [
        {
            "id": 1,
            "amount_usd": "50.50",
            "merchant_category": "Groceries",
            "channel": "POS",
            "created_at": "2026-12-09T08:00:00Z"
        },
        {
            "id": 2,
            "amount_usd": "900.00",
            "merchant_category": "Electronics",
            "channel": "Online",
            "created_at": "2026-12-09T09:00:00Z"
        }
    ]

    predictions = [
        {
            "id": 1,
            "transaction_id": 1,
            "fraud_probability": 0.001,
            "threshold": 0.0215,
            "is_fraud": 0,
            "prediction": "Legitimate",
            "model_name": "LightGBM - Baseline",
            "model_version": "1.0.0",
            "created_at": "2026-12-09T08:00:00Z"
        },
        {
            "id": 2,
            "transaction_id": 2,
            "fraud_probability": 0.85,
            "threshold": 0.0215,
            "is_fraud": 1,
            "prediction": "Fraud Alert",
            "model_name": "LightGBM - Baseline",
            "model_version": "1.0.0",
            "created_at": "2026-12-09T09:00:00Z"
        }
    ]

    # TEST 1: Pagination

    assert calculate_offset(1, 25) == 0
    assert calculate_offset(2, 25) == 25
    assert calculate_offset(3, 25) == 50

    print("PASS: Pagination offset")

    # TEST 2: Invalid pagination

    try:

        calculate_offset(0, 25)

    except ValueError:

        print("PASS: Invalid pagination rejected")

    else:

        raise AssertionError(
            "Invalid pagination accepted"
        )

    # TEST 3: Transaction preparation

    transaction_df = prepare_transactions(
        transactions
    )

    assert len(transaction_df) == 2

    assert pd.api.types.is_numeric_dtype(
        transaction_df["amount_usd"]
    )

    print("PASS: Transaction preparation")

    # TEST 4: Timezone conversion

    assert str(
        transaction_df["created_at"].dt.tz
    ) == "Asia/Kolkata"

    assert transaction_df.iloc[0][
        "created_at"
    ].hour == 13

    assert transaction_df.iloc[0][
        "created_at"
    ].minute == 30

    print("PASS: IST timezone conversion")

    # TEST 5: Prediction preparation

    prediction_df = prepare_predictions(
        predictions
    )

    assert prediction_df.iloc[1][
        "fraud_score_percent"
    ] == 85.0

    print("PASS: Fraud score conversion")

    # TEST 6: Amount sorting

    sorted_df = sort_records(
        transaction_df,
        "amount_usd",
        ascending=False
    )

    assert sorted_df.iloc[0]["id"] == 2

    print("PASS: Transaction amount sorting")

    # TEST 7: Risk score sorting

    sorted_df = sort_records(
        prediction_df,
        "fraud_probability",
        ascending=False
    )

    assert sorted_df.iloc[0]["is_fraud"] == 1

    print("PASS: Fraud score sorting")

    # TEST 8: Chronological sorting

    sorted_df = sort_records(
        transaction_df,
        "created_at",
        ascending=False
    )

    assert sorted_df.iloc[0]["id"] == 2

    print("PASS: Chronological sorting")

    # TEST 9: Empty records

    assert prepare_transactions([]).empty
    assert prepare_predictions([]).empty

    print("PASS: Empty history handling")

    # TEST 10: CSV export

    csv_data = export_csv(
        prediction_df
    )

    exported = pd.read_csv(
        BytesIO(csv_data)
    )

    assert len(exported) == 2

    assert exported["id"].tolist() == [1, 2]

    assert exported["is_fraud"].tolist() == [0, 1]

    print("PASS: CSV export integrity")

    print("\n" + "=" * 60)

    print("ALL 10 HISTORY DASHBOARD TESTS PASSED")

    print("=" * 60)


if __name__ == "__main__":
    main()
