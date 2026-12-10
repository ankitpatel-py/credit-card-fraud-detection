from pathlib import Path

import mlflow
import pandas as pd

from mlflow.pyfunc import PythonModel


class FraudPyFuncModel(PythonModel):

    def load_context(self, context):

        from src.predictor import FraudPredictor

        artifact_path = Path(
            context.artifacts["fraud_bundle"]
        )

        if not artifact_path.is_file():

            raise FileNotFoundError(
                "Packaged fraud model unavailable"
            )

        self.predictor = FraudPredictor(
            model_path=artifact_path
        )

    def predict(self, context, model_input, params=None):

        from src.config import INPUT_FEATURES

        if not isinstance(model_input, pd.DataFrame):

            raise TypeError(
                "Expected a Pandas DataFrame"
            )

        if model_input.empty:

            raise ValueError(
                "Transaction dataset is empty"
            )

        missing = [

            feature

            for feature in INPUT_FEATURES

            if feature not in model_input.columns
        ]

        if missing:

            raise ValueError(
                f"Missing features: {missing}"
            )

        transactions = model_input[
            list(INPUT_FEATURES)
        ].copy()

        results = self.predictor.predict_batch(
            transactions
        )

        return results[[
            "fraud_probability",
            "is_fraud",
            "prediction"
        ]].reset_index(drop=True)


mlflow.models.set_model(
    FraudPyFuncModel()
)
