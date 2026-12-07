import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from src.config import MODEL_PATH
from src.feature_engineering import create_features
from src.preprocessing import preprocess_transactions


class FraudPredictor:
    """
    Reusable credit card fraud prediction engine.
    """

    def __init__(
        self,
        model_path: Path = MODEL_PATH
    ):

        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        # Load trusted local model artifact
        self.artifact = joblib.load(
            self.model_path
        )

        self.model = self.artifact["model"]

        self.preprocessor = (
            self.artifact["preprocessor"]
        )

        self.features = self.artifact["features"]

        self.threshold = float(
            self.artifact["threshold"]
        )

        self.calibration_method = (
            self.artifact["calibration_method"]
        )

        self.calibrator = (
            self.artifact["calibrator"]
        )

        self.model_name = (
            self.artifact["model_name"]
        )

        self.model_version = (
            self.artifact["version"]
        )

        if self.artifact["input_format"] != "dense_float32":
            raise ValueError(
                "Unsupported model input format."
            )

        self.fraud_class_index = int(
            np.flatnonzero(
                np.asarray(self.model.classes_) == 1
            )[0]
        )

    def calibrate_probabilities(
        self,
        probabilities
    ):

        probabilities = np.asarray(
            probabilities,
            dtype=np.float64
        )

        if self.calibration_method == "Uncalibrated":

            return probabilities

        elif self.calibration_method == "Sigmoid":

            p = np.clip(
                probabilities,
                1e-7,
                1 - 1e-7
            )

            logits = np.log(
                p / (1 - p)
            ).reshape(-1, 1)

            return self.calibrator.predict_proba(
                logits
            )[:, 1]

        elif self.calibration_method == "Isotonic":

            return self.calibrator.predict(
                probabilities
            )

        raise ValueError(
            "Unsupported calibration method."
        )

    def predict_batch(
        self,
        transactions: pd.DataFrame
    ) -> pd.DataFrame:

        # Step 1: Feature engineering
        engineered = create_features(
            transactions
        )

        # Step 2: Preserve trained feature order
        engineered = engineered[self.features]

        # Step 3: Preprocessing
        processed = preprocess_transactions(
            engineered,
            self.preprocessor
        )

        # Step 4: Generate fraud probabilities
        raw_probabilities = (
            self.model.predict_proba(processed)[
                :, self.fraud_class_index
            ]
        )

        # Step 5: Probability calibration
        probabilities = self.calibrate_probabilities(
            raw_probabilities
        )

        if not np.isfinite(probabilities).all():
            raise ValueError("Invalid model probabilities.")

        if not (
            (probabilities >= 0) &
            (probabilities <= 1)
        ).all():
            raise ValueError("Probabilities outside [0, 1].")

        # Step 6: Apply optimized threshold
        predictions = (
            probabilities >= self.threshold
        ).astype(int)

        # Step 7: Generate structured results
        results = pd.DataFrame(
            {
                "fraud_probability": probabilities,

                "is_fraud": predictions,

                "prediction": np.where(
                    predictions == 1,
                    "Fraud Alert",
                    "Legitimate"
                )
            },
            index=transactions.index
        )

        return results

    def predict_single(
        self,
        transaction: dict
    ) -> dict:

        df = pd.DataFrame([transaction])

        result = self.predict_batch(df).iloc[0]

        return {
            "fraud_probability": float(
                result["fraud_probability"]
            ),

            "is_fraud": int(
                result["is_fraud"]
            ),

            "prediction": str(
                result["prediction"]
            ),

            "threshold": self.threshold,

            "model": self.model_name,

            "model_version": self.model_version
        }

    def get_model_info(self) -> dict:

        return {
            "model": self.model_name,
            "version": self.model_version,
            "threshold": self.threshold,
            "calibration": self.calibration_method,
            "feature_count": len(self.features)
        }