import hashlib

from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from src.config import (
    DATA_DIR,
    INPUT_FEATURES,
    MODEL_PATH
)

from src.predictor import FraudPredictor

from monitoring.config import (
    MONITORING_DIR,
    REFERENCE_PATH,
    REFERENCE_SAMPLE_SIZE,
    RANDOM_STATE,
    SCORE_COLUMN
)


def file_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def main():

    print("\nBUILDING MONITORING REFERENCE")
    print("=" * 60)

    source = DATA_DIR / "train.csv"

    df = pd.read_csv(

        source,

        usecols=[
            *INPUT_FEATURES,
            "is_fraud"
        ]
    )

    print("Original dataset:", df.shape)

    # Reconstruct the original training partition

    train, _ = train_test_split(

        df,

        test_size=0.2,

        stratify=df["is_fraud"],

        random_state=RANDOM_STATE
    )

    print("Training partition:", train.shape)

    # Create reproducible stratified sample

    sample, _ = train_test_split(

        train,

        train_size=REFERENCE_SAMPLE_SIZE,

        stratify=train["is_fraud"],

        random_state=RANDOM_STATE
    )

    sample = sample.reset_index(drop=True)

    X = sample[list(INPUT_FEATURES)].copy()

    predictor = FraudPredictor()

    # Generate reference model scores

    predictions = predictor.predict_batch(X)

    scores = predictions[
        "fraud_probability"
    ].to_numpy(dtype=float)

    assert len(scores) == len(X)

    assert np.isfinite(scores).all()

    assert ((scores >= 0) & (scores <= 1)).all()

    X[SCORE_COLUMN] = scores

    # Create versioned reference artifact

    reference = {

        "data": X,

        "metadata": {

            "sample_size": len(X),

            "source": "stratified_training_partition",

            "source_rows": len(df),

            "training_rows": len(train),

            "random_state": RANDOM_STATE,

            "model": predictor.model_name,

            "model_version": predictor.model_version,

            "threshold": float(
                predictor.threshold
            ),

            "model_sha256": file_sha256(
                MODEL_PATH
            ),

            "source_sha256": file_sha256(
                source
            ),

            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "reference_alert_rate": float(

                (scores >= predictor.threshold).mean()

                * 100
            ),

            "reference_mean_score": float(
                scores.mean()
            ),

            "sample_fraud_label_rate": float(

                sample["is_fraud"].mean()

                * 100
            )
        }
    }

    MONITORING_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(

        reference,

        REFERENCE_PATH,

        compress=3
    )

    print("\nREFERENCE METADATA")

    for key, value in reference[
        "metadata"
    ].items():

        print(f"{key:30s}: {value}")

    print("\nReference shape:", X.shape)

    print("Saved to:", REFERENCE_PATH)

    print("\nPASS: Monitoring reference created")


if __name__ == "__main__":
    main()
