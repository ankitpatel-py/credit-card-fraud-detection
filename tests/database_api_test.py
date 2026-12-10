import os
import json
import uuid

import requests
import numpy as np
import pandas as pd

from sqlalchemy import select

from database.connection import SessionLocal

from database.models import (
    Transaction,
    Prediction,
    FraudAlert
)

from src.config import (
    DATA_DIR,
    REPORT_DIR,
    INPUT_FEATURES
)


BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8001"
)


def request(method, endpoint, payload=None):

    response = requests.request(
        method=method,
        url=BASE_URL + endpoint,
        json=payload,
        timeout=30
    )

    return response


def get_summary():

    response = request(
        "GET",
        "/analytics/summary"
    )

    response.raise_for_status()

    return response.json()


def main():

    print("\n" + "=" * 60)
    print("DATABASE API INTEGRATION TEST")
    print("=" * 60)

    raw = pd.read_csv(
        DATA_DIR / "test.csv"
    )

    saved = pd.read_csv(
        REPORT_DIR / "test_predictions.csv"
    )

    np.testing.assert_array_equal(
        raw["id"].to_numpy(),
        saved["id"].to_numpy()
    )

    legitimate_position = np.flatnonzero(
        saved["is_fraud"].to_numpy() == 0
    )[0]

    fraud_position = np.flatnonzero(
        saved["is_fraud"].to_numpy() == 1
    )[0]

    positions = [
        legitimate_position,
        fraud_position
    ]

    samples = json.loads(
        raw.iloc[positions][INPUT_FEATURES]
        .to_json(
            orient="records",
            double_precision=15
        )
    )

    legitimate = samples[0]
    fraudulent = samples[1]

    before = get_summary()

    # TEST 1: Legitimate prediction persistence

    response = request(
        "POST",
        "/predict",
        legitimate
    )

    response.raise_for_status()

    assert response.json()["is_fraud"] == 0

    legitimate_request_id = uuid.UUID(
        response.headers["X-Request-ID"]
    )

    with SessionLocal() as db:

        transaction = db.scalars(
            select(Transaction).where(
                Transaction.request_id
                == legitimate_request_id
            )
        ).one()

        assert len(transaction.predictions) == 1

        prediction = transaction.predictions[0]

        assert prediction.is_fraud == 0
        assert prediction.fraud_alert is None

    print("PASS: Legitimate prediction persistence")

    # TEST 2: Fraud alert persistence

    response = request(
        "POST",
        "/predict",
        fraudulent
    )

    response.raise_for_status()

    assert response.json()["is_fraud"] == 1

    fraud_request_id = uuid.UUID(
        response.headers["X-Request-ID"]
    )

    with SessionLocal() as db:

        transaction = db.scalars(
            select(Transaction).where(
                Transaction.request_id
                == fraud_request_id
            )
        ).one()

        assert len(transaction.predictions) == 1

        prediction = transaction.predictions[0]

        assert prediction.is_fraud == 1

        alert = prediction.fraud_alert

        assert alert is not None
        assert alert.status == "OPEN"

        alert_id = alert.id
        transaction_id = transaction.id

    print("PASS: Fraud prediction persistence")
    print("PASS: Automatic fraud alert creation")

    # TEST 3: Batch persistence

    response = request(
        "POST",
        "/predict/batch",
        {
            "transactions": [
                legitimate,
                fraudulent
            ]
        }
    )

    response.raise_for_status()

    assert response.json()[
        "total_transactions"
    ] == 2

    batch_request_id = uuid.UUID(
        response.headers["X-Request-ID"]
    )

    with SessionLocal() as db:

        records = db.scalars(
            select(Transaction).where(
                Transaction.request_id
                == batch_request_id
            )
        ).all()

        assert len(records) == 2

        predictions = [
            prediction
            for transaction in records
            for prediction in transaction.predictions
        ]

        assert len(predictions) == 2

        assert sum(
            p.is_fraud for p in predictions
        ) == 1

        assert sum(
            p.fraud_alert is not None
            for p in predictions
        ) == 1

    print("PASS: Batch persistence")

    # TEST 4: Transaction history

    response = request(
        "GET",
        "/transactions"
    )

    response.raise_for_status()

    assert isinstance(
        response.json(), list
    )

    response = request(
        "GET",
        f"/transactions/{transaction_id}"
    )

    response.raise_for_status()

    assert response.json()["id"] == transaction_id

    print("PASS: Transaction history")

    # TEST 5: Prediction filtering

    response = request(
        "GET",
        "/predictions?is_fraud=1"
    )

    response.raise_for_status()

    predictions = response.json()

    assert len(predictions) > 0

    assert all(
        item["is_fraud"] == 1
        for item in predictions
    )

    print("PASS: Prediction filtering")

    # TEST 6: Alert history

    response = request(
        "GET",
        "/alerts?status=OPEN"
    )

    response.raise_for_status()

    alerts = response.json()

    assert len(alerts) > 0

    assert all(
        item["status"] == "OPEN"
        for item in alerts
    )

    print("PASS: Alert filtering")

    # TEST 7: Invalid status transition

    response = request(
        "PATCH",
        f"/alerts/{alert_id}",
        {"status": "CONFIRMED"}
    )

    assert response.status_code == 409

    print("PASS: Invalid status transition rejected")

    # TEST 8: Start investigation

    response = request(
        "PATCH",
        f"/alerts/{alert_id}",
        {"status": "UNDER_REVIEW"}
    )

    response.raise_for_status()

    assert response.json()[
        "status"
    ] == "UNDER_REVIEW"

    print("PASS: Start fraud investigation")

    # TEST 9: Complete demonstration investigation

    response = request(
        "PATCH",
        f"/alerts/{alert_id}",
        {"status": "DISMISSED"}
    )

    response.raise_for_status()

    assert response.json()[
        "status"
    ] == "DISMISSED"

    assert response.json()[
        "reviewed_at"
    ] is not None

    print("PASS: Complete demonstration investigation")

    # TEST 10: Analytics consistency

    after = get_summary()

    assert (
        after["total_transactions"]
        - before["total_transactions"]
    ) == 4

    assert (
        after["total_predictions"]
        - before["total_predictions"]
    ) == 4

    assert (
        after["fraud_predictions"]
        - before["fraud_predictions"]
    ) == 2

    assert (
        after["open_alerts"]
        - before["open_alerts"]
    ) == 1

    assert (
        after["dismissed_alerts"]
        - before["dismissed_alerts"]
    ) == 1

    print("PASS: Analytics consistency")

    print("\nANALYTICS SUMMARY")
    print("=" * 60)

    print(json.dumps(after, indent=4))

    print("\nALL DATABASE API TESTS PASSED")


if __name__ == "__main__":
    main()
