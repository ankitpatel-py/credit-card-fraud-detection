import joblib
import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    REPORT_DIR,
    INPUT_FEATURES,
    ENGINEERED_FEATURES
)

from src.feature_engineering import create_features
from src.predictor import FraudPredictor


def main():

    # Load inference engine
    predictor = FraudPredictor()

    print("\nMODEL INFORMATION")
    print("=" * 60)

    for key, value in predictor.get_model_info().items():
        print(f"{key}: {value}")

    # Load raw test transactions
    raw_test = pd.read_csv(
        DATA_DIR / "test.csv"
    )

    # Load previously engineered data
    saved_data = joblib.load(
        DATA_DIR /
        "processed" /
        "feature_engineered_data.joblib"
    )

    expected_features = saved_data["X_test_fe"]
    expected_ids = np.asarray(saved_data["test_ids"])

    # Verify transaction alignment
    np.testing.assert_array_equal(
        raw_test["id"].to_numpy(),
        expected_ids
    )

    # Select representative sample
    rng = np.random.default_rng(42)

    positions = rng.choice(
        len(raw_test),
        size=min(1000, len(raw_test)),
        replace=False
    )

    sample = raw_test.iloc[positions][
        INPUT_FEATURES
    ].copy()

    # Test 1: Feature engineering
    actual_features = create_features(sample)

    expected = expected_features.iloc[positions]

    np.testing.assert_allclose(
        actual_features[
            ENGINEERED_FEATURES
        ].to_numpy(dtype=float),

        expected[
            ENGINEERED_FEATURES
        ].to_numpy(dtype=float),

        rtol=1e-7,
        atol=1e-9
    )

    print("\nPASS: Feature engineering consistency")

    # Test 2: Batch prediction
    batch_results = predictor.predict_batch(sample)

    notebook_predictions = pd.read_csv(
        REPORT_DIR / "test_predictions.csv"
    )

    np.testing.assert_array_equal(
        notebook_predictions["id"].to_numpy(),
        expected_ids
    )

    expected_predictions = (
        notebook_predictions.iloc[positions]
    )

    np.testing.assert_allclose(
        batch_results["fraud_probability"].to_numpy(),

        expected_predictions[
            "fraud_probability"
        ].to_numpy(),

        rtol=1e-5,
        atol=1e-6
    )

    np.testing.assert_array_equal(
        batch_results["is_fraud"].to_numpy(),

        expected_predictions["is_fraud"].to_numpy()
    )

    print("PASS: Notebook prediction consistency")

    # Test 3: Single transaction prediction
    transaction = sample.iloc[0].to_dict()

    single_result = predictor.predict_single(
        transaction
    )

    np.testing.assert_allclose(
        single_result["fraud_probability"],

        batch_results.iloc[0]["fraud_probability"],

        rtol=1e-5,
        atol=1e-6
    )

    assert (
        single_result["is_fraud"] ==
        batch_results.iloc[0]["is_fraud"]
    )

    print("PASS: Single transaction consistency")

    print("\nSAMPLE PREDICTION")
    print("=" * 60)

    for key, value in single_result.items():
        print(f"{key}: {value}")

    print("\nBATCH PREDICTIONS")
    print(batch_results.head())

    print("\nAll smoke tests passed successfully.")


if __name__ == "__main__":
    main()