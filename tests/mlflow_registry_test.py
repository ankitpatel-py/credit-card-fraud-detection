import json
import os
import subprocess
import sys
import tempfile

from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd

from src.config import (
    MODEL_PATH,
    REPORT_DIR
)

from src.predictor import FraudPredictor

from monitoring.config import REFERENCE_PATH

from experiments.config import TRACKING_URI

from experiments.utils import file_sha256

from experiments.model_inputs import (
    prepare_model_inputs
)

from experiments.register_model import (
    verify_parity
)


def main():

    print("\nMLFLOW REGISTRY VERIFICATION")
    print("=" * 65)

    record = json.loads(

        (
            REPORT_DIR

            / "experiments"

            / "registered_model.json"

        ).read_text()
    )

    name = record["registered_model_name"]

    registry_version = record["registered_version"]

    mlflow.set_tracking_uri(TRACKING_URI)

    client = mlflow.MlflowClient()

    # TEST 1

    client.get_registered_model(name)

    print("PASS: Registered model exists")

    # TEST 2

    registered = client.get_model_version(

        name,

        registry_version
    )

    assert registered.status == "READY"

    print("PASS: Registry version ready")

    # TEST 3

    candidate = client.get_model_version_by_alias(

        name,

        "candidate"
    )

    assert str(candidate.version) == str(
        registry_version
    )

    print("PASS: Candidate alias")

    # TEST 4

    assert registered.tags[
        "model_sha256"
    ] == file_sha256(MODEL_PATH)

    print("PASS: Model artifact identity")

    # TEST 5

    run = client.get_run(
        record["packaging_run_id"]
    )

    assert run.info.status == "FINISHED"

    assert run.data.tags[
        "training_executed"
    ] == "false"

    print("PASS: Packaging run integrity")

    # TEST 6

    uri = record["registered_uri"]

    model = mlflow.pyfunc.load_model(uri)

    signature = model.metadata.signature

    assert signature is not None

    assert len(signature.inputs.inputs) == 23

    assert len(signature.outputs.inputs) == 3

    print("PASS: Model input/output signature")

    # Prepare both predicted classes.

    reference = joblib.load(
        REFERENCE_PATH
    )["data"]

    predictor = FraudPredictor(
        model_path=MODEL_PATH
    )

    threshold = predictor.threshold

    flagged = reference[
        reference["fraud_probability"] >= threshold
    ]

    unflagged = reference[
        reference["fraud_probability"] < threshold
    ]

    sample = pd.concat([

        flagged.sample(
            n=min(100, len(flagged)),
            random_state=123
        ),

        unflagged.sample(
            n=min(100, len(unflagged)),
            random_state=123
        )

    ], ignore_index=True)

    X = prepare_model_inputs(sample)

    expected = predictor.predict_batch(
        X
    ).reset_index(drop=True)

    expected = expected[[

        "fraud_probability",

        "is_fraud",

        "prediction"
    ]]

    # TEST 7

    actual = model.predict(X)

    error = verify_parity(
        expected,
        actual
    )

    print("PASS: Registered model prediction parity")

    print("Maximum score error:", error)

    # TEST 8

    alias_model = mlflow.pyfunc.load_model(
        f"models:/{name}@candidate"
    )

    verify_parity(

        expected,

        alias_model.predict(X)
    )

    print("PASS: Alias prediction parity")

    # TEST 9

    verify_parity(

        expected.head(1),

        model.predict(X.head(1))
    )

    print("PASS: Single transaction prediction")

    # TEST 10

    try:

        model.predict(
            X.drop(columns=[X.columns[0]])
        )

    except Exception as exc:

        print(
            "PASS: Missing feature rejected:",
            type(exc).__name__
        )

    else:

        raise AssertionError(
            "Missing feature accepted"
        )

    # TEST 11: Fresh process without project directory.

    with tempfile.TemporaryDirectory() as tmp:

        directory = Path(tmp)

        input_path = directory / "inputs.json"

        output_path = directory / "outputs.json"

        X.to_json(

            input_path,

            orient="table",

            double_precision=15
        )

        script = '''

import sys
import mlflow
import pandas as pd

mlflow.set_tracking_uri(sys.argv[1])

model = mlflow.pyfunc.load_model(sys.argv[2])

inputs = pd.read_json(
    sys.argv[3],
    orient="table"
)

outputs = model.predict(inputs)

outputs.to_json(
    sys.argv[4],
    orient="table",
    double_precision=15
)

print("Fresh-process model inference passed")
'''

        environment = os.environ.copy()

        environment.pop(
            "PYTHONPATH",
            None
        )

        subprocess.run(

            [

                sys.executable,

                "-c",

                script,

                TRACKING_URI,

                uri,

                str(input_path),

                str(output_path)
            ],

            cwd=directory,

            env=environment,

            check=True,

            timeout=180
        )

        isolated = pd.read_json(

            output_path,

            orient="table"
        )

        verify_parity(

            expected,

            isolated
        )

    print("PASS: Fresh-process packaged inference")

    # TEST 12

    assert file_sha256(MODEL_PATH) == (

        record["model_sha256"]
    )

    print("PASS: Original production artifact unchanged")

    print("\nREGISTRY SUMMARY")
    print("=" * 65)

    print("Registered model:", name)

    print("Registry version:", registry_version)

    print("Candidate alias verified")

    print("Verification samples:", len(X))

    print("Maximum score error:", error)

    print("\nALL 12 MODEL REGISTRY TESTS PASSED")


if __name__ == "__main__":

    main()
