import json
import math
import subprocess

import joblib
import numpy as np
import requests

from src.config import (
    BASE_DIR,
    MODEL_PATH,
    INPUT_FEATURES
)

from src.predictor import FraudPredictor

from monitoring.config import REFERENCE_PATH

from experiments.model_inputs import prepare_model_inputs

from experiments.utils import file_sha256


BASE_URL = "http://127.0.0.1:8002"

TIMEOUT = 60


def request(method, endpoint, expected=200, **kwargs):

    response = requests.request(

        method,

        BASE_URL + endpoint,

        timeout=TIMEOUT,

        **kwargs
    )

    assert response.status_code == expected, (

        f"{endpoint}: HTTP {response.status_code}\n"

        f"{response.text[:500]}"
    )

    return response


def get(endpoint, **kwargs):

    return request(
        "GET",
        endpoint,
        **kwargs
    ).json()


def verify_prediction(expected, actual):

    assert math.isclose(

        float(expected["fraud_probability"]),

        float(actual["fraud_probability"]),

        rel_tol=1e-6,

        abs_tol=1e-8
    )

    assert int(expected["is_fraud"]) == (
        actual["is_fraud"]
    )

    assert expected["prediction"] == (
        actual["prediction"]
    )


def assert_test_database():

    # Verify the API container is using
    # our isolated database before POST requests.

    output = subprocess.check_output(

        [

            "docker", "exec",

            "fraud-api-test",

            "python", "-c",

            (
                "from database.connection import engine; "
                "from sqlalchemy import text; "
                "with_connection = engine.connect(); "
                "print(with_connection.execute("
                "text('SELECT current_database()')"
                ").scalar()); "
                "with_connection.close()"
            )
        ],

        cwd=BASE_DIR,

        text=True
    ).strip()

    assert output.splitlines()[-1] == (
        "fraud_detection_test"
    ), output


def main():

    print("\nDOCKER API INTEGRATION VERIFICATION")
    print("=" * 70)

    model_hash = file_sha256(MODEL_PATH)

    reference_hash = file_sha256(
        REFERENCE_PATH
    )

    # TEST 1: Database isolation

    assert_test_database()

    print("PASS: Isolated test database")

    # TEST 2: API health

    health = get("/health")

    assert health["status"] == "healthy"

    assert health["model_loaded"] is True

    assert health["database_connected"] is True

    print("PASS: Container API health")

    predictor = FraudPredictor()

    # TEST 3: Model identity

    model_info = get("/model/info")

    assert model_info == predictor.get_model_info()

    print("PASS: Model information matches host")

    reference = joblib.load(
        REFERENCE_PATH
    )["data"]

    flagged = reference[
        reference["fraud_probability"]
        >= predictor.threshold
    ]

    legitimate = reference[
        reference["fraud_probability"]
        < predictor.threshold
    ]

    # Select one transaction from each
    # predicted class.

    sample = reference.loc[

        [

            legitimate.index[0],

            flagged.index[0]

        ]
    ]

    X = prepare_model_inputs(sample)

    transactions = json.loads(

        X.to_json(
            orient="records",
            double_precision=15
        )
    )

    # Use the JSON-round-tripped inputs for
    # the expected host predictions.

    import pandas as pd

    expected = predictor.predict_batch(

        pd.DataFrame(transactions)
    ).reset_index(drop=True)

    before = get("/analytics/summary")

    # TEST 4: Legitimate prediction

    response = request(

        "POST",

        "/predict",

        json=transactions[0]
    )

    verify_prediction(

        expected.iloc[0],

        response.json()
    )

    assert response.json()["is_fraud"] == 0

    print("PASS: Legitimate transaction prediction")

    # TEST 5: Fraud alert prediction

    fraud = request(

        "POST",

        "/predict",

        json=transactions[1]
    ).json()

    verify_prediction(
        expected.iloc[1],
        fraud
    )

    assert fraud["is_fraud"] == 1

    print("PASS: Fraud alert prediction")

    # TEST 6: Batch prediction

    batch = request(

        "POST",

        "/predict/batch",

        json={
            "transactions": transactions
        }
    ).json()

    assert batch["total_transactions"] == 2

    assert len(batch["predictions"]) == 2

    for index, actual in enumerate(
        batch["predictions"]
    ):

        verify_prediction(

            expected.iloc[index],

            actual
        )

    print("PASS: Batch prediction parity")

    # TEST 7: Validation

    invalid = transactions[0].copy()

    invalid["amount_usd"] = -100

    request(

        "POST",

        "/predict",

        expected=422,

        json=invalid
    )

    print("PASS: Invalid transaction rejected")

    # TEST 8: Request tracking headers

    assert response.headers.get(
        "X-Request-ID"
    )

    assert response.headers.get(
        "X-Process-Time-Ms"
    )

    print("PASS: Request tracking headers")

    # TEST 9: Database persistence

    after = get("/analytics/summary")

    assert after["total_transactions"] == (

        before["total_transactions"] + 4
    )

    assert after["total_predictions"] == (

        before["total_predictions"] + 4
    )

    assert after["fraud_predictions"] == (

        before["fraud_predictions"] + 2
    )

    assert after["open_alerts"] == (

        before["open_alerts"] + 2
    )

    print("PASS: PostgreSQL persistence and alerts")

    # TEST 10: Transaction history

    history = get(

        "/transactions",

        params={"limit": 10}
    )

    assert len(history) >= 4

    print("PASS: Transaction history")

    # TEST 11: SHAP explanation

    explanation = request(

        "POST",

        "/explain",

        json=transactions[1]
    ).json()

    assert explanation["feature_count"] == 69

    assert len(explanation["contributions"]) == 69

    assert math.isclose(

        explanation["fraud_probability"],

        fraud["fraud_probability"],

        abs_tol=1e-8,

        rel_tol=1e-6
    )

    print("PASS: SHAP explanation endpoint")

    # TEST 12: Monitoring reference

    monitoring = get("/monitoring/reference")

    assert monitoring

    print("PASS: Monitoring reference endpoint")

    # TEST 13: Drift monitoring

    drift = get(

        "/monitoring/drift",

        params={"sample_size": 100}
    )

    assert "overall_status" in drift

    print(
        "Monitoring status:",
        drift["overall_status"]
    )

    print("PASS: Drift monitoring endpoint")

    # TEST 14: Explanation and monitoring
    # must not create additional predictions.

    final = get("/analytics/summary")

    assert final["total_transactions"] == (
        after["total_transactions"]
    )

    assert final["total_predictions"] == (
        after["total_predictions"]
    )

    print("PASS: Read-only analytics integrity")

    # TEST 15: Original artifact integrity

    assert file_sha256(MODEL_PATH) == model_hash

    assert file_sha256(
        REFERENCE_PATH
    ) == reference_hash

    print("PASS: Original artifacts unchanged")

    print("\nINTEGRATION TEST SUMMARY")
    print("=" * 70)

    print("Model:", model_info["model"])

    print("Version:", model_info["version"])

    print(
        "New test transactions:",

        final["total_transactions"]
        - before["total_transactions"]
    )

    print(
        "New fraud alerts:",

        final["open_alerts"]
        - before["open_alerts"]
    )

    print("\nALL 15 DOCKER API TESTS PASSED")


if __name__ == "__main__":

    main()
