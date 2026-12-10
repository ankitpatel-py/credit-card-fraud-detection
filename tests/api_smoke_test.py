import json
import requests
import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    REPORT_DIR,
    INPUT_FEATURES
)

from src.predictor import FraudPredictor


BASE_URL = "http://127.0.0.1:8001"
TIMEOUT = 60


def send_request(method, endpoint, payload=None):

    return requests.request(
        method=method,
        url=BASE_URL + endpoint,
        json=payload,
        timeout=TIMEOUT
    )


def main():

    predictor = FraudPredictor()

    df = pd.read_csv(
        DATA_DIR / "test.csv"
    )

    saved_predictions = pd.read_csv(
        REPORT_DIR / "test_predictions.csv"
    )

    # Verify dataset alignment
    np.testing.assert_array_equal(
        df["id"].to_numpy(),
        saved_predictions["id"].to_numpy()
    )

    # Select examples from both predicted classes
    legitimate_positions = np.flatnonzero(
        saved_predictions["is_fraud"].to_numpy() == 0
    )[:5]

    fraud_positions = np.flatnonzero(
        saved_predictions["is_fraud"].to_numpy() == 1
    )[:5]

    positions = np.concatenate([
        legitimate_positions,
        fraud_positions
    ])

    assert len(positions) == 10

    sample = df.iloc[positions][INPUT_FEATURES]

    transactions = json.loads(
        sample.to_json(
            orient="records",
            double_precision=15
        )
    )

    print("\n" + "=" * 60)
    print("FRAUD DETECTION API TESTING")
    print("=" * 60)

    # TEST 1: Health endpoint

    response = send_request("GET", "/health")

    response.raise_for_status()

    assert response.json()["model_loaded"] is True

    print("PASS: Health endpoint")

    # TEST 2: Model information

    response = send_request("GET", "/model/info")

    response.raise_for_status()

    info = response.json()

    assert info["model"] == predictor.model_name
    assert info["threshold"] == predictor.threshold

    print("PASS: Model information endpoint")

    # TEST 3: Legitimate transaction

    response = send_request(
        "POST",
        "/predict",
        transactions[0]
    )

    response.raise_for_status()

    legitimate_result = response.json()

    expected = predictor.predict_single(
        transactions[0]
    )

    np.testing.assert_allclose(
        legitimate_result["fraud_probability"],
        expected["fraud_probability"],
        rtol=1e-5,
        atol=1e-6
    )

    assert legitimate_result["is_fraud"] == 0

    print("PASS: Legitimate transaction")

    print(json.dumps(
        legitimate_result,
        indent=4
    ))

    # TEST 4: Fraud alert transaction

    response = send_request(
        "POST",
        "/predict",
        transactions[5]
    )

    response.raise_for_status()

    fraud_result = response.json()

    expected = predictor.predict_single(
        transactions[5]
    )

    np.testing.assert_allclose(
        fraud_result["fraud_probability"],
        expected["fraud_probability"],
        rtol=1e-5,
        atol=1e-6
    )

    assert fraud_result["is_fraud"] == 1

    print("\nPASS: Fraud alert transaction")

    print(json.dumps(
        fraud_result,
        indent=4
    ))

    # TEST 5: Batch predictions

    response = send_request(
        "POST",
        "/predict/batch",
        {"transactions": transactions}
    )

    response.raise_for_status()

    batch = response.json()

    expected_batch = predictor.predict_batch(
        pd.DataFrame(transactions)
    )

    assert batch["total_transactions"] == 10

    np.testing.assert_allclose(
        [
            row["fraud_probability"]
            for row in batch["predictions"]
        ],
        expected_batch["fraud_probability"].to_numpy(),
        rtol=1e-5,
        atol=1e-6
    )

    np.testing.assert_array_equal(
        [
            row["is_fraud"]
            for row in batch["predictions"]
        ],
        expected_batch["is_fraud"].to_numpy()
    )

    assert batch["legitimate_count"] == 5
    assert batch["fraud_alert_count"] == 5

    print("\nPASS: Batch predictions")

    # TEST 6: Missing feature

    invalid = transactions[0].copy()

    del invalid["amount_usd"]

    response = send_request(
        "POST", "/predict", invalid
    )

    assert response.status_code == 422

    print("PASS: Missing feature validation")

    # TEST 7: Invalid data type

    invalid = transactions[0].copy()

    invalid["amount_usd"] = "invalid"

    response = send_request(
        "POST", "/predict", invalid
    )

    assert response.status_code == 422

    print("PASS: Invalid data type validation")

    # TEST 8: Invalid binary value

    invalid = transactions[0].copy()

    invalid["used_vpn"] = 5

    response = send_request(
        "POST", "/predict", invalid
    )

    assert response.status_code == 422

    print("PASS: Binary feature validation")

    # TEST 9: Empty batch

    response = send_request(
        "POST",
        "/predict/batch",
        {"transactions": []}
    )

    assert response.status_code == 422

    print("PASS: Empty batch validation")

    # TEST 10: Unexpected feature

    invalid = transactions[0].copy()

    invalid["is_fraud"] = 1

    response = send_request(
        "POST", "/predict", invalid
    )

    assert response.status_code == 422

    print("PASS: Unexpected feature validation")

    print("\n" + "=" * 60)
    print("ALL 10 API TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
