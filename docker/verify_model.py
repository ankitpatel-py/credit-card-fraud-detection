import json

import joblib
import numpy as np
import pandas as pd

from src.config import MODEL_PATH
from src.predictor import FraudPredictor


REFERENCE_PATH = (
    MODEL_PATH.parent.parent
    / "data"
    / "monitoring"
    / "reference_distribution.joblib"
)


def main():

    predictor = FraudPredictor()

    reference = joblib.load(
        REFERENCE_PATH
    )["data"]

    flagged = reference[
        reference["fraud_probability"]
        >= predictor.threshold
    ]

    unflagged = reference[
        reference["fraud_probability"]
        < predictor.threshold
    ]

    assert len(flagged) > 0
    assert len(unflagged) > 0

    sample = pd.concat([

        flagged.sample(
            n=min(100, len(flagged)),
            random_state=42
        ),

        unflagged.sample(
            n=min(100, len(unflagged)),
            random_state=42
        )

    ], ignore_index=True)

    expected_scores = sample[
        "fraud_probability"
    ].to_numpy(dtype=float)

    expected_classes = (
        expected_scores >= predictor.threshold
    ).astype(int)

    result = predictor.predict_batch(sample)

    actual_scores = result[
        "fraud_probability"
    ].to_numpy(dtype=float)

    actual_classes = result[
        "is_fraud"
    ].to_numpy(dtype=int)

    np.testing.assert_allclose(

        actual_scores,

        expected_scores,

        atol=1e-8,

        rtol=1e-6
    )

    np.testing.assert_array_equal(

        actual_classes,

        expected_classes
    )

    error = float(

        np.max(
            np.abs(
                actual_scores - expected_scores
            )
        )
    )

    print("\nDOCKER MODEL VERIFICATION")
    print("=" * 60)

    print("PASS: Model loaded")
    print("PASS: Feature engineering executed")
    print("PASS: Preprocessing executed")
    print("PASS: LightGBM inference executed")
    print("PASS: Fraud score parity")
    print("PASS: Classification parity")

    print("\nRESULTS")

    print(json.dumps({

        "model": predictor.model_name,

        "model_version": predictor.model_version,

        "threshold": predictor.threshold,

        "verification_samples": len(sample),

        "maximum_score_error": error,

        "classification_agreement": 1.0

    }, indent=2))

    print("\nALL DOCKER MODEL TESTS PASSED")


if __name__ == "__main__":

    main()
