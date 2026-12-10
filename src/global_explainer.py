import numpy as np
import pandas as pd

from src.feature_engineering import create_features
from src.preprocessing import preprocess_transactions


def aggregate_contributions(values, names, labels):

    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels)

    flagged = labels == 1
    legitimate = labels == 0

    results = []

    for index, name in enumerate(names):

        column = values[:, index]

        results.append({

            "feature": name.split("__", 1)[-1],

            "transformed_feature": name,

            "mean_abs_shap": float(
                np.abs(column).mean()
            ),

            "mean_shap": float(
                column.mean()
            ),

            "std_shap": float(
                column.std()
            ),

            "positive_percent": float(
                (column > 0).mean() * 100
            ),

            "negative_percent": float(
                (column < 0).mean() * 100
            ),

            "flagged_mean_abs_shap": (
                float(np.abs(column[flagged]).mean())
                if flagged.any()
                else None
            ),

            "legitimate_mean_abs_shap": (
                float(np.abs(column[legitimate]).mean())
                if legitimate.any()
                else None
            )
        })

    results.sort(
        key=lambda item: item["mean_abs_shap"],
        reverse=True
    )

    for rank, item in enumerate(results, start=1):

        item["rank"] = rank

    return results


class GlobalFraudExplainer:

    def __init__(self, explainer):

        self.explainer = explainer

        self.predictor = explainer.predictor

        self.booster = explainer.booster

        self.preprocessor = explainer.preprocessor

        self.feature_names = explainer.feature_names


    def explain_batch(
        self,
        transactions,
        stored_scores,
        stored_labels
    ):

        if not transactions:

            raise ValueError("No transactions available")

        n = len(transactions)

        scores = np.asarray(
            stored_scores,
            dtype=float
        )

        labels = np.asarray(
            stored_labels,
            dtype=int
        )

        if scores.shape != (n,) or labels.shape != (n,):

            raise ValueError("Sample alignment error")

        # Step 1: Reuse production preprocessing

        df = pd.DataFrame(transactions)

        engineered = create_features(df)

        engineered = engineered[
            list(self.predictor.features)
        ]

        X = preprocess_transactions(
            engineered,
            self.preprocessor
        )

        # Step 2: Compute all SHAP values together

        contributions = np.asarray(

            self.booster.predict(
                X,
                pred_contrib=True
            ),

            dtype=float
        )

        expected_shape = (
            n,
            len(self.feature_names) + 1
        )

        if contributions.shape != expected_shape:

            raise ValueError(
                "Unexpected SHAP dimensions"
            )

        if not np.isfinite(contributions).all():

            raise ValueError(
                "Non-finite SHAP contributions"
            )

        shap_values = contributions[:, :-1]

        base_values = contributions[:, -1]

        # Step 3: Mathematical reconstruction

        raw_margins = np.asarray(

            self.booster.predict(
                X,
                raw_score=True
            ),

            dtype=float
        )

        reconstructed_margins = (
            base_values
            + shap_values.sum(axis=1)
        )

        margin_error = np.abs(
            raw_margins - reconstructed_margins
        )

        if not np.allclose(

            raw_margins,

            reconstructed_margins,

            atol=1e-6,

            rtol=1e-6
        ):

            raise ValueError(
                "Batch SHAP reconstruction failed"
            )

        # Numerically stable sigmoid

        exp_values = np.exp(
            -np.abs(reconstructed_margins)
        )

        reconstructed_scores = np.where(

            reconstructed_margins >= 0,

            1 / (1 + exp_values),

            exp_values / (1 + exp_values)
        )

        score_error = np.abs(
            reconstructed_scores - scores
        )

        if not np.allclose(

            reconstructed_scores,

            scores,

            atol=1e-6,

            rtol=1e-6
        ):

            raise ValueError(
                "Stored prediction score mismatch"
            )

        reconstructed_labels = (
            reconstructed_scores
            >= self.predictor.threshold
        ).astype(int)

        if not np.array_equal(
            reconstructed_labels,
            labels
        ):

            raise ValueError(
                "Stored prediction class mismatch"
            )

        # Step 4: Global importance aggregation

        importance = aggregate_contributions(

            shap_values,

            self.feature_names,

            labels
        )

        return {

            "method": "LightGBM TreeSHAP",

            "output_space": "raw_margin_log_odds",

            "sample_size": n,

            "feature_count": len(
                self.feature_names
            ),

            "flagged_count": int(
                (labels == 1).sum()
            ),

            "legitimate_count": int(
                (labels == 0).sum()
            ),

            "model": self.predictor.model_name,

            "model_version": self.predictor.model_version,

            "threshold": float(
                self.predictor.threshold
            ),

            "max_margin_error": float(
                margin_error.max()
            ),

            "max_score_error": float(
                score_error.max()
            ),

            "mean_base_value": float(
                base_values.mean()
            ),

            "importance": importance
        }
