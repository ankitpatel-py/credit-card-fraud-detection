import json
import requests
import pandas as pd

from src.config import DATA_DIR, INPUT_FEATURES


BASE_URL = "http://127.0.0.1:8001"


def main():

    df = pd.read_csv(
        DATA_DIR / "test.csv",
        nrows=1
    )

    transaction = json.loads(
        df[INPUT_FEATURES].to_json(
            orient="records",
            double_precision=15
        )
    )[0]

    test_cases = [
        ("Invalid weekday", "day_of_week", 7),
        ("Invalid hour", "time_of_day_hour", 24),
        ("Fractional hour", "time_of_day_hour", 12.5),
        ("Negative amount", "amount_usd", -100),
        ("Zero balance", "account_balance_usd", 0),
        ("Negative balance", "account_balance_usd", -100),
        ("Invalid merchant risk", "merchant_risk_score", 101),
        ("Invalid velocity", "velocity_score", -1),
        ("Invalid card type", "card_type", "Unknown"),
        ("Invalid channel", "channel", "Unknown"),
        ("Invalid device", "device_type", "Unknown"),
        ("Invalid merchant", "merchant_category", "Unknown"),
        ("Invalid authentication", "auth_method", "Unknown")
    ]

    for name, field, value in test_cases:

        invalid = transaction.copy()
        invalid[field] = value

        response = requests.post(
            BASE_URL + "/predict",
            json=invalid,
            timeout=30
        )

        assert response.status_code == 422, (
            f"{name}: {response.text}"
        )

        body = response.json()

        assert "request_id" in body

        assert (
            response.headers["X-Request-ID"]
            == body["request_id"]
        )

        assert any(
            error["field"].endswith(field)
            for error in body["details"]
        )

        assert all(
            "input" not in error
            for error in body["details"]
        )

        print(f"PASS: {name}")

    # Valid transaction and response headers
    response = requests.post(
        BASE_URL + "/predict",
        json=transaction,
        timeout=30
    )

    response.raise_for_status()

    assert "X-Request-ID" in response.headers
    assert "X-Process-Time-Ms" in response.headers

    assert float(
        response.headers["X-Process-Time-Ms"]
    ) >= 0

    print("PASS: Valid transaction and request tracking")

    print("\nALL 14 ADVANCED TESTS PASSED")


if __name__ == "__main__":
    main()
