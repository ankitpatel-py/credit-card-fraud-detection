import json
import math

import numpy as np
import pandas as pd

from dashboard.api_client import FraudAPIClient, APIError
from src.config import DATA_DIR, INPUT_FEATURES


def verify_explanation(result):

    contributions = result["contributions"]

    assert len(contributions) == result["feature_count"]
    assert result["feature_count"] == 69

    margin = (
        result["base_value"]
        + sum(
            item["shap_value"]
            for item in contributions
        )
    )

    assert math.isclose(
        margin,
        result["raw_margin"],
        abs_tol=1e-5
    )

    assert math.isclose(
        result["reconstructed_probability"],
        result["fraud_probability"],
        abs_tol=1e-6
    )

    assert all(
        np.isfinite(item["shap_value"])
        for item in contributions
    )

    assert result["is_fraud"] == int(
        result["fraud_probability"]
        >= result["threshold"]
    )


def main():

    print("\nEXPLAINABILITY API TESTS")
    print("=" * 60)

    client = FraudAPIClient()

    before = client.analytics_summary()

    # Test 1: Raw transaction explanation

    df = pd.read_csv(
        DATA_DIR / "test.csv",
        nrows=1
    )

    transaction = json.loads(
        df[list(INPUT_FEATURES)]
        .iloc[0]
        .to_json(double_precision=15)
    )

    result = client.explain(transaction)

    verify_explanation(result)

    print("PASS: Transaction explanation")

    # Test 2: Mathematical reconstruction

    assert result["score_error"] < 1e-6

    print("PASS: SHAP score reconstruction")

    # Test 3: Historical alert explanation

    alerts = client.investigation_queue(limit=1)

    assert alerts, "No stored alerts available"

    alert = alerts[0]

    alert_id = alert["alert"]["id"]

    explanation = client.explain_alert(alert_id)

    verify_explanation(explanation)

    print("PASS: Stored alert explanation")

    # Test 4: Historical consistency

    assert math.isclose(
        explanation["fraud_probability"],
        alert["prediction"]["fraud_probability"],
        abs_tol=1e-6
    )

    print("PASS: Historical prediction consistency")

    # Test 5: Missing alert

    try:
        client.explain_alert(-1)

    except APIError as exc:
        assert "404" in str(exc)

    else:
        raise AssertionError("Missing alert accepted")

    print("PASS: Missing alert rejected")

    # Test 6: Invalid input

    try:
        client.explain({})

    except APIError as exc:
        assert "422" in str(exc)

    else:
        raise AssertionError("Invalid input accepted")

    print("PASS: Invalid input rejected")

    # Test 7: Database integrity

    after = client.analytics_summary()

    assert before == after, (
        "Unexpected analytics changes"
    )

    print("PASS: Explanation is read-only")

    print("\nHISTORICAL ALERT DETAILS")

    print("Alert ID:", alert_id)
    print("Fraud score:", explanation["fraud_probability"])
    print("Feature count:", explanation["feature_count"])
    print("Margin error:", explanation["margin_error"])
    print("Score error:", explanation["score_error"])

    print("\n" + "=" * 60)
    print("ALL 7 EXPLAINABILITY API TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
