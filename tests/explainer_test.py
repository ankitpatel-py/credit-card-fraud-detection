import json
import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    REPORT_DIR,
    INPUT_FEATURES
)

from src.predictor import FraudPredictor
from src.explainer import FraudExplainer
from api.schemas import TransactionInput


def main():

    print("\nSHAP EXPLAINABILITY TESTS")
    print("=" * 65)

    # Test 1: Initialize explainer

    predictor = FraudPredictor()

    explainer = FraudExplainer(predictor)

    print("PASS: Explainer initialization")

    # Test 2: Load and align test data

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

    print("PASS: Source data alignment")

    # Test legitimate and flagged transactions

    for label, name in [
        (0, "LEGITIMATE"),
        (1, "FRAUD ALERT")
    ]:

        position = np.flatnonzero(
            saved["is_fraud"].to_numpy() == label
        )[0]

        sample = raw.iloc[position][
            list(INPUT_FEATURES)
        ]

        transaction = json.loads(
            sample.to_json(
                double_precision=15
            )
        )

        transaction = (
            TransactionInput
            .model_validate(transaction)
            .model_dump()
        )

        result = explainer.explain(
            transaction
        )

        # Classification verification

        assert result["is_fraud"] == label

        # Mathematical verification

        assert result["margin_error"] < 1e-5
        assert result["score_error"] < 1e-6

        assert result["feature_count"] == len(
            explainer.feature_names
        )

        assert len(
            result["contributions"]
        ) == result["feature_count"]

        assert np.isfinite(
            result["fraud_probability"]
        )

        expected_score = float(
            saved.iloc[position]["fraud_probability"]
        )

        np.testing.assert_allclose(
            result["fraud_probability"],
            expected_score,
            atol=1e-6,
            rtol=1e-6
        )

        # Verify contribution ranking

        importance = [
            item["absolute_importance"]
            for item in result["contributions"]
        ]

        assert importance == sorted(
            importance,
            reverse=True
        )

        print("\n" + "=" * 65)
        print(name)
        print("=" * 65)

        for key in [
            "fraud_probability",
            "base_value",
            "raw_margin",
            "reconstructed_margin",
            "reconstructed_probability",
            "margin_error",
            "score_error",
            "feature_count"
        ]:
            print(f"{key:30s}: {result[key]}")

        print("\nTOP 10 SHAP CONTRIBUTIONS")

        for item in result["contributions"][:10]:

            print(
                f"{item['feature']:40s}"
                f"{item['shap_value']:+.6f}"
            )

        print(f"\nPASS: {name} explanation")

    print("\n" + "=" * 65)
    print("ALL EXPLAINABILITY TESTS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()
