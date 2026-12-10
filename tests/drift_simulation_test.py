import json

import numpy as np
import pandas as pd

from src.config import INPUT_FEATURES, MODEL_PATH
from src.predictor import FraudPredictor

from monitoring.config import (
    REFERENCE_PATH,
    SCORE_COLUMN
)

from monitoring.build_reference import file_sha256
from monitoring.reference_manager import ReferenceManager
from monitoring.simulator import DriftSimulator


def get_feature(report, name):

    return next(
        item
        for item in report["features"]
        if item["feature"] == name
    )


def main():

    print("\nDRIFT SIMULATION VERIFICATION")
    print("=" * 65)

    reference_hash_before = file_sha256(
        REFERENCE_PATH
    )

    model_hash_before = file_sha256(
        MODEL_PATH
    )

    predictor = FraudPredictor()

    manager = ReferenceManager(predictor)

    reference = manager.get_data()

    simulator = DriftSimulator(
        reference,
        predictor
    )

    # TEST 1: Stable baseline

    baseline = simulator.run("stable_baseline")

    assert baseline["stable_count"] == 24

    assert all(
        np.isclose(item["psi"], 0)
        for item in baseline["features"]
    )

    print("PASS: Stable baseline")

    # TEST 2: Natural sampling

    natural = simulator.run("natural_sampling")

    assert natural["current_size"] == 2000
    assert natural["feature_count"] == 24

    print("PASS: Natural sampling")

    # TEST 3: Amount drift

    amount = simulator.run("amount_drift")

    assert get_feature(
        amount,
        "amount_usd"
    )["status"] == "SIGNIFICANT"

    print("PASS: Transaction amount drift")

    # TEST 4: Velocity drift

    velocity = simulator.run("velocity_drift")

    assert get_feature(
        velocity,
        "txn_count_last_24h"
    )["status"] == "SIGNIFICANT"

    print("PASS: Transaction velocity drift")

    # TEST 5: Authentication drift

    authentication = simulator.run(
        "authentication_drift"
    )

    assert get_feature(
        authentication,
        "auth_method"
    )["status"] == "SIGNIFICANT"

    print("PASS: Authentication drift")

    # TEST 6: Binary security drift

    security = simulator.run("security_drift")

    for feature in [
        "used_vpn",
        "ip_country_mismatch",
        "billing_shipping_mismatch"
    ]:

        assert get_feature(
            security,
            feature
        )["status"] == "SIGNIFICANT"

    print("PASS: Binary security drift")

    # TEST 7: Artificial prediction drift

    prediction = simulator.run("prediction_drift")

    assert prediction["score_psi"] > 0

    assert prediction["score_source"] == (
        "artificial_score_shift"
    )

    assert prediction["alert_rate_change_pp"] > 0

    print("PASS: Artificial prediction drift")

    # TEST 8: Combined drift

    combined = simulator.run("combined_drift")

    assert combined["significant_count"] >= 2

    print("PASS: Combined feature drift")

    # TEST 9: Reproducibility

    first = simulator.create_scenario(
        "security_drift",
        sample_size=100
    )

    second = simulator.create_scenario(
        "security_drift",
        sample_size=100
    )

    pd.testing.assert_frame_equal(
        first,
        second,
        check_exact=False,
        rtol=1e-9,
        atol=1e-10
    )

    print("PASS: Reproducible simulations")

    # TEST 10: Model prediction consistency

    modified = simulator.create_scenario(
        "amount_drift",
        sample_size=100
    )

    actual = predictor.predict_batch(
        modified[list(INPUT_FEATURES)]
    )

    np.testing.assert_allclose(
        modified[SCORE_COLUMN],
        actual["fraud_probability"],
        atol=1e-6,
        rtol=1e-6
    )

    print("PASS: Production model score consistency")

    # TEST 11: Valid score range

    shifted = simulator.create_scenario(
        "prediction_drift"
    )

    scores = shifted[SCORE_COLUMN].to_numpy(
        dtype=float
    )

    assert np.isfinite(scores).all()

    assert (
        (scores >= 0) & (scores <= 1)
    ).all()

    print("PASS: Valid simulated score range")

    # TEST 12: Score-only drift preserves inputs

    unchanged = simulator.create_scenario(
        "natural_sampling"
    )

    pd.testing.assert_frame_equal(
        unchanged[list(INPUT_FEATURES)],
        shifted[list(INPUT_FEATURES)]
    )

    print("PASS: Score-only simulation preserves inputs")

    # TEST 13: Reference integrity

    pd.testing.assert_frame_equal(
        simulator.reference,
        reference
    )

    print("PASS: Reference data unchanged")

    # TEST 14: Artifact integrity

    assert file_sha256(
        REFERENCE_PATH
    ) == reference_hash_before

    assert file_sha256(
        MODEL_PATH
    ) == model_hash_before

    print("PASS: Reference and model artifacts unchanged")

    # TEST 15: Report integrity

    reports = [
        baseline,
        natural,
        amount,
        velocity,
        authentication,
        security,
        prediction,
        combined
    ]

    for report in reports:

        assert report["feature_count"] == 24

        assert (
            report["stable_count"]
            + report["moderate_count"]
            + report["significant_count"]
            == 24
        )

        assert all(
            np.isfinite(item["psi"])
            and item["psi"] >= 0
            for item in report["features"]
        )

        json.dumps(
            report,
            allow_nan=False
        )

    print("PASS: Simulation report integrity")

    # TEST 16: Invalid scenario handling

    try:

        simulator.run("invalid_scenario")

    except ValueError:

        pass

    else:

        raise AssertionError(
            "Invalid scenario accepted"
        )

    print("PASS: Invalid scenario rejected")

    print("\nSIMULATION TEST SUMMARY")
    print("=" * 65)

    for report in reports:

        print(
            f"{report['scenario']:24s}"
            f" Significant: "
            f"{report['significant_count']:2d}"
            f" | Score PSI: "
            f"{report['score_psi']:.6f}"
        )

    print("\n" + "=" * 65)

    print("ALL 16 DRIFT SIMULATION TESTS PASSED")

    print("=" * 65)


if __name__ == "__main__":
    main()
