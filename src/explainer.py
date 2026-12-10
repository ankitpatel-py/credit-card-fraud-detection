import math
import numpy as np
import pandas as pd

from src.feature_engineering import create_features
from src.preprocessing import preprocess_transactions


class FraudExplainer:

    def __init__(self, predictor):

        self.predictor = predictor
        self.model = predictor.model
        self.preprocessor = predictor.preprocessor

        if not hasattr(self.model, "booster_"):
            raise ValueError(
                "A fitted LightGBM model is required."
            )

        if predictor.calibration_method.lower() != "uncalibrated":
            raise ValueError(
                "Only uncalibrated models are supported."
            )

        if list(self.model.classes_) != [0, 1]:
            raise ValueError(
                "Unexpected model class ordering."
            )

        self.booster = self.model.booster_

        self.feature_names = (
            self.preprocessor
            .get_feature_names_out()
            .tolist()
        )

    @staticmethod
    def sigmoid(value):

        if value >= 0:
            return 1 / (1 + math.exp(-value))

        exp_value = math.exp(value)

        return exp_value / (1 + exp_value)

    def explain(self, transaction):

        # Step 1: Feature engineering

        df = pd.DataFrame([transaction])

        engineered = create_features(df)

        engineered = engineered[
            list(self.predictor.features)
        ]

        # Step 2: Production preprocessing

        X = preprocess_transactions(
            engineered,
            self.preprocessor
        )

        if X.shape[1] != len(self.feature_names):
            raise ValueError(
                "Feature count mismatch."
            )

        # Step 3: Native TreeSHAP

        contributions = np.asarray(
            self.booster.predict(
                X,
                pred_contrib=True
            )
        )

        expected_shape = (
            1,
            X.shape[1] + 1
        )

        if contributions.shape != expected_shape:
            raise ValueError(
                f"Unexpected SHAP shape: "
                f"{contributions.shape}"
            )

        if not np.isfinite(contributions).all():
            raise ValueError(
                "Invalid SHAP contribution values."
            )

        values = contributions[0, :-1]

        base_value = float(
            contributions[0, -1]
        )

        # Step 4: Raw margin reconstruction

        raw_margin = float(
            self.booster.predict(
                X,
                raw_score=True
            )[0]
        )

        reconstructed_margin = (
            base_value + float(values.sum())
        )

        margin_error = abs(
            raw_margin - reconstructed_margin
        )

        if not np.isclose(
            raw_margin,
            reconstructed_margin,
            atol=1e-6,
            rtol=1e-6
        ):
            raise ValueError(
                "SHAP additivity check failed."
            )

        # Step 5: Probability reconstruction

        reconstructed_score = self.sigmoid(
            reconstructed_margin
        )

        result = self.predictor.predict_single(
            transaction
        )

        model_score = float(
            result["fraud_probability"]
        )

        score_error = abs(
            model_score - reconstructed_score
        )

        if not np.isclose(
            model_score,
            reconstructed_score,
            atol=1e-6,
            rtol=1e-6
        ):
            raise ValueError(
                "SHAP score reconstruction failed."
            )

        # Step 6: Feature contribution records

        features = []

        for index, name in enumerate(
            self.feature_names
        ):

            shap_value = float(values[index])

            clean_name = name.split(
                "__",
                maxsplit=1
            )[-1]

            if shap_value > 0:
                direction = "increases_score"

            elif shap_value < 0:
                direction = "decreases_score"

            else:
                direction = "neutral"

            features.append({
                "feature": clean_name,
                "transformed_feature": name,
                "transformed_value": float(X[0, index]),
                "shap_value": shap_value,
                "absolute_importance": abs(shap_value),
                "direction": direction
            })

        features.sort(
            key=lambda item: item["absolute_importance"],
            reverse=True
        )

        return {
            "method": "LightGBM TreeSHAP",
            "output_space": "raw_margin_log_odds",
            "base_value": base_value,
            "raw_margin": raw_margin,
            "reconstructed_margin": reconstructed_margin,
            "fraud_probability": model_score,
            "reconstructed_probability": reconstructed_score,
            "margin_error": margin_error,
            "score_error": score_error,
            "threshold": float(result["threshold"]),
            "is_fraud": int(result["is_fraud"]),
            "prediction": result["prediction"],
            "model": result["model"],
            "model_version": result["model_version"],
            "feature_count": len(features),
            "contributions": features
        }
