import joblib
import numpy as np
import pandas as pd

from monitoring.config import (
    REFERENCE_PATH,
    MONITORED_FEATURES
)

from monitoring.drift_engine import (
    calculate_psi,
    numeric_drift,
    categorical_drift,
    detect_drift,
    drift_status
)


def main():

    print("\nDRIFT ENGINE VERIFICATION")
    print("=" * 60)

    # TEST 1: Identical distributions

    psi = calculate_psi(

        [40, 30, 20, 10],

        [40, 30, 20, 10]
    )

    assert np.isclose(psi, 0)

    print("PASS: Identical distributions")

    # TEST 2: Known PSI calculation

    p = np.array([0.4, 0.3, 0.2, 0.1])

    q = np.array([0.2, 0.25, 0.3, 0.25])

    expected = np.sum(

        (q - p) * np.log(q / p)
    )

    actual = calculate_psi(p, q)

    assert np.isclose(expected, actual)

    print("PASS: PSI mathematical calculation")

    # TEST 3: Numerical distribution shift

    rng = np.random.default_rng(42)

    reference = rng.normal(
        100,
        10,
        10000
    )

    shifted = rng.normal(
        150,
        10,
        10000
    )

    result = numeric_drift(
        reference,
        shifted
    )

    assert result["status"] == "SIGNIFICANT"

    assert result["ks_statistic"] > 0.5

    print("PASS: Numerical drift detected")

    # TEST 4: Identical numerical samples

    result = numeric_drift(

        reference,

        reference.copy()
    )

    assert np.isclose(result["psi"], 0)

    assert np.isclose(
        result["ks_statistic"],
        0
    )

    print("PASS: Stable numerical distribution")

    # TEST 5: Constant reference

    result = numeric_drift(

        np.ones(100),

        np.full(100, 2.0)
    )

    assert result["status"] == "SIGNIFICANT"

    print("PASS: Constant feature drift")

    # TEST 6: Categorical stability

    reference_categories = (

        ["A"] * 50

        + ["B"] * 30

        + ["C"] * 20
    )

    result = categorical_drift(

        reference_categories,

        reference_categories
    )

    assert np.isclose(result["psi"], 0)

    print("PASS: Stable categorical distribution")

    # TEST 7: Previously unseen category

    result = categorical_drift(

        reference_categories,

        ["D"] * 100
    )

    assert result["status"] == "SIGNIFICANT"

    assert result["unseen_categories"] == ["D"]

    print("PASS: Unseen category detected")

    # TEST 8: Missing value handling

    result = numeric_drift(

        [1, 2, 3, 4],

        [1, 2, np.nan, np.nan]
    )

    assert result["current_missing_percent"] == 50

    assert np.isfinite(result["psi"])

    result = categorical_drift(

        ["A", "B"],

        ["A", None]
    )

    assert result["current_missing_percent"] == 50

    print("PASS: Missing value handling")

    # TEST 9: Zero-frequency bins

    psi = calculate_psi(

        [100, 0],

        [0, 100]
    )

    assert np.isfinite(psi)

    assert psi > 0.25

    print("PASS: Zero-frequency bin handling")

    # TEST 10: Threshold boundaries

    assert drift_status(0.0) == "STABLE"

    assert drift_status(0.0999) == "STABLE"

    assert drift_status(0.10) == "MODERATE"

    assert drift_status(0.2499) == "MODERATE"

    assert drift_status(0.25) == "SIGNIFICANT"

    print("PASS: Drift threshold boundaries")

    # TEST 11: Actual reference artifact

    artifact = joblib.load(
        REFERENCE_PATH
    )

    df = artifact["data"]

    metadata = artifact["metadata"]

    assert len(df) == 10000

    assert df.shape[1] == 24

    assert set(MONITORED_FEATURES).issubset(
        df.columns
    )

    assert len(metadata["model_sha256"]) == 64

    print("PASS: Reference artifact integrity")

    # TEST 12: Full distribution comparison

    report = detect_drift(

        df,

        df.copy()
    )

    assert report["feature_count"] == 24

    assert report["stable_count"] == 24

    assert report["significant_count"] == 0

    print("PASS: All reference distributions stable")

    # TEST 13: Insufficient sample warning

    report = detect_drift(

        df,

        df.head(20)
    )

    assert report["sufficient_sample"] is False

    print("PASS: Small sample warning")

    # TEST 14: Controlled transaction drift

    shifted = df.copy()

    shifted["amount_usd"] *= 5

    report = detect_drift(

        df,

        shifted
    )

    amount = next(

        row

        for row in report["features"]

        if row["feature"] == "amount_usd"
    )

    assert amount["status"] == "SIGNIFICANT"

    print("PASS: Controlled amount drift")

    print("\nCONTROLLED DRIFT RESULTS")
    print("=" * 60)

    print("Reference mean amount:", amount["reference_mean"])

    print("Current mean amount:", amount["current_mean"])

    print("Amount PSI:", amount["psi"])

    print("Amount KS statistic:", amount["ks_statistic"])

    print("Drift status:", amount["status"])

    print("\n" + "=" * 60)

    print("ALL 14 DRIFT ENGINE TESTS PASSED")

    print("=" * 60)


if __name__ == "__main__":
    main()
