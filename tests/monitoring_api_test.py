import math
import requests

from monitoring.config import (
    MIN_CURRENT_SAMPLE_SIZE,
    MAX_CURRENT_SAMPLE_SIZE
)

from monitoring.reference_manager import (

    validate_reference_metadata,

    ReferenceCompatibilityError
)

from src.predictor import FraudPredictor


BASE_URL = "http://127.0.0.1:8001"


def get(path, params=None):

    response = requests.get(

        BASE_URL + path,

        params=params,

        timeout=60
    )

    response.raise_for_status()

    return response.json()


def main():

    print("\nMONITORING API VERIFICATION")
    print("=" * 65)

    before = get("/analytics/summary")

    # TEST 1: Monitoring readiness

    health = get("/monitoring/health")

    assert health["status"] == "healthy"

    assert health["reference_loaded"] is True

    assert health["model_compatible"] is True

    print("PASS: Monitoring health")

    # TEST 2: Reference metadata

    metadata = get("/monitoring/reference")

    assert metadata["sample_size"] == 10000

    assert len(metadata["model_sha256"]) == 64

    print("PASS: Reference metadata")

    # TEST 3: Model compatibility

    predictor = FraudPredictor()

    validate_reference_metadata(

        metadata,

        predictor,

        metadata["model_sha256"]
    )

    try:

        validate_reference_metadata(

            metadata,

            predictor,

            "0" * 64
        )

    except ReferenceCompatibilityError:

        pass

    else:

        raise AssertionError(
            "Invalid model hash accepted"
        )

    print("PASS: Model hash mismatch rejected")

    # TEST 4: Drift report generation

    report = get(

        "/monitoring/drift",

        params={"sample_size": 1000}
    )

    assert report["reference_size"] == 10000

    assert report["feature_count"] == 24

    assert len(report["features"]) == 24

    print("PASS: All 24 monitored distributions")

    # TEST 5: Sample size constraints

    n = report["current_size"]

    assert 1 <= n <= 1000

    assert report["current_sample"][
        "actual_sample_size"
    ] == n

    assert (

        report["current_sample"]["flagged_count"]

        + report["current_sample"]["legitimate_count"]

        == n
    )

    print("PASS: Current sample integrity")

    # TEST 6: Drift classification counts

    assert (

        report["stable_count"]

        + report["moderate_count"]

        + report["significant_count"]

        == 24
    )

    inputs = report["input_drift"]

    assert (

        inputs["stable_count"]

        + inputs["moderate_count"]

        + inputs["significant_count"]

        == 23
    )

    print("PASS: Drift classification counts")

    # TEST 7: Feature PSI values

    for item in report["features"]:

        assert math.isfinite(item["psi"])

        assert item["psi"] >= 0

        assert item["status"] in [

            "STABLE",

            "MODERATE",

            "SIGNIFICANT"
        ]

    print("PASS: Valid PSI statistics")

    # TEST 8: Distribution normalization

    for item in report["features"]:

        distribution = item["distribution"]

        labels = distribution["labels"]

        reference = distribution["reference_percent"]

        current = distribution["current_percent"]

        assert len(labels) == len(reference)

        assert len(labels) == len(current)

        assert math.isclose(

            sum(reference),

            100,

            abs_tol=1e-6
        )

        assert math.isclose(

            sum(current),

            100,

            abs_tol=1e-6
        )

    print("PASS: Distribution percentages")

    # TEST 9: Prediction drift

    prediction = report["prediction_drift"]

    score_feature = next(

        item

        for item in report["features"]

        if item["feature"] == "fraud_probability"
    )

    assert prediction["psi"] == score_feature["psi"]

    assert prediction["status"] == score_feature["status"]

    print("PASS: Prediction drift consistency")

    # TEST 10: Alert rate calculation

    expected_rate = (

        report["current_sample"]["flagged_count"]

        / n

        * 100
    )

    assert math.isclose(

        prediction["current_alert_rate_percent"],

        expected_rate,

        abs_tol=1e-9
    )

    expected_change = (

        prediction["current_alert_rate_percent"]

        - prediction["reference_alert_rate_percent"]
    )

    assert math.isclose(

        prediction["alert_rate_change_pp"],

        expected_change,

        abs_tol=1e-9
    )

    print("PASS: Alert rate calculations")

    # TEST 11: Sample warnings

    small = get(

        "/monitoring/drift",

        params={"sample_size": 1}
    )

    assert small["current_size"] == 1

    assert small["sufficient_sample"] is False

    assert small["overall_status"] == (
        "INSUFFICIENT_SAMPLE"
    )

    assert report["sufficient_sample"] == (

        n >= MIN_CURRENT_SAMPLE_SIZE
    )

    print("PASS: Insufficient sample handling")

    # TEST 12: Invalid sample size

    for invalid in [

        0,

        MAX_CURRENT_SAMPLE_SIZE + 1
    ]:

        response = requests.get(

            BASE_URL + "/monitoring/drift",

            params={"sample_size": invalid},

            timeout=10
        )

        assert response.status_code == 422

    print("PASS: Invalid sample sizes rejected")

    # TEST 13: Existing backend functionality

    health = get("/health")

    assert health["status"] == "healthy"

    assert health["model_loaded"] is True

    assert health["database_connected"] is True

    print("PASS: Existing backend remains healthy")

    # TEST 14: Database integrity

    after = get("/analytics/summary")

    assert before == after

    print("PASS: Monitoring is read-only")

    print("\nACTUAL MONITORING RESULTS")
    print("=" * 65)

    for key in [

        "reference_size",

        "current_size",

        "stable_count",

        "moderate_count",

        "significant_count",

        "overall_status"
    ]:

        print(f"{key:30s}: {report[key]}")

    print("\nTOP 10 DRIFTED FEATURES")
    print("=" * 65)

    for item in report["features"][:10]:

        print(

            f"{item['feature']:32s}"

            f"{item['psi']:.6f}  "

            f"{item['status']}"
        )

    print("\n" + "=" * 65)

    print("ALL 14 MONITORING API TESTS PASSED")

    print("=" * 65)


if __name__ == "__main__":
    main()
