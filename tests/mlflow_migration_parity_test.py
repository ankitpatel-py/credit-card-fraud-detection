import joblib
import mlflow
import numpy as np

from pathlib import Path

from mlflow import MlflowClient

from experiments.model_inputs import (
    prepare_model_inputs
)

from src.predictor import FraudPredictor
from src.config import INPUT_FEATURES


BASE_DIR = Path(__file__).resolve().parents[1]

ORIGINAL_URI = "http://127.0.0.1:5000"

DOCKER_URI = "http://127.0.0.1:5001"

MODEL_NAME = "CreditCardFraudDetector"

MODEL_VERSION = "2"


def load_model(uri, model_uri):

    mlflow.set_tracking_uri(uri)

    mlflow.set_registry_uri(uri)

    return mlflow.pyfunc.load_model(model_uri)


def verify_parity(expected, actual):

    expected = expected.reset_index(drop=True)

    actual = actual.reset_index(drop=True)

    assert list(expected.columns) == (
        list(actual.columns)
    )

    assert len(expected) == len(actual)

    np.testing.assert_allclose(
        expected["fraud_probability"],
        actual["fraud_probability"],
        atol=1e-8,
        rtol=1e-6
    )

    np.testing.assert_array_equal(
        expected["is_fraud"],
        actual["is_fraud"]
    )

    np.testing.assert_array_equal(
        expected["prediction"],
        actual["prediction"]
    )

    maximum_error = np.max(
        np.abs(
            expected["fraud_probability"]
            - actual["fraud_probability"]
        )
    )

    return float(maximum_error)


def main():

    reference = joblib.load(
        BASE_DIR
        / "data/monitoring"
        / "reference_distribution.joblib"
    )

    data = reference["data"]

    sample = data.sample(
        n=200,
        random_state=42
    )

    inputs = prepare_model_inputs(
        sample[INPUT_FEATURES].copy()
    )

    model_uri = (
        f"models:/{MODEL_NAME}/{MODEL_VERSION}"
    )

    print("\nMLFLOW MODEL MIGRATION PARITY")
    print("=" * 65)

    original = load_model(
        ORIGINAL_URI,
        model_uri
    )

    expected = original.predict(inputs)

    print("PASS: Original registered model loaded")

    migrated = load_model(
        DOCKER_URI,
        model_uri
    )

    actual = migrated.predict(inputs)

    print("PASS: Docker registered model loaded")

    error = verify_parity(
        expected,
        actual
    )

    print("PASS: Registry prediction parity")
    print("Maximum score difference:", error)

    predictor = FraudPredictor()

    production = predictor.predict_batch(inputs)

    production_error = verify_parity(
        production,
        actual
    )

    print("PASS: Production model parity")

    print(
        "Maximum production score difference:",
        production_error
    )

    original_client = MlflowClient(
        tracking_uri=ORIGINAL_URI,
        registry_uri=ORIGINAL_URI
    )

    docker_client = MlflowClient(
        tracking_uri=DOCKER_URI,
        registry_uri=DOCKER_URI
    )

    source_aliases = original_client.get_registered_model(
        MODEL_NAME
    ).aliases

    restored_aliases = docker_client.get_registered_model(
        MODEL_NAME
    ).aliases

    assert source_aliases == restored_aliases

    print("PASS: Registry aliases preserved")

    print("Aliases:", restored_aliases)

    print("Samples:", len(inputs))

    print(
        "\nALL 5 MODEL MIGRATION PARITY TESTS PASSED"
    )


if __name__ == "__main__":

    main()
