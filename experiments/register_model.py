import json
import shutil
import tempfile

from pathlib import Path
from importlib.metadata import version

import joblib
import mlflow
import numpy as np
import pandas as pd

from mlflow.models import infer_signature

from src.config import (
    BASE_DIR,
    MODEL_PATH,
    REPORT_DIR
)

from src.predictor import FraudPredictor

from monitoring.config import REFERENCE_PATH

from experiments.config import (
    TRACKING_URI,
    EVALUATION_EXPERIMENT,
    REGISTERED_MODEL_NAME
)

from experiments.model_inputs import (
    prepare_model_inputs
)

from experiments.utils import (
    file_sha256,
    get_git_metadata
)


def verify_parity(expected, actual):

    assert len(expected) == len(actual)

    assert list(expected.columns) == list(
        actual.columns
    )

    np.testing.assert_allclose(

        actual["fraud_probability"],

        expected["fraud_probability"],

        atol=1e-8,

        rtol=1e-6
    )

    np.testing.assert_array_equal(

        actual["is_fraud"],

        expected["is_fraud"]
    )

    np.testing.assert_array_equal(

        actual["prediction"],

        expected["prediction"]
    )

    return float(

        np.max(

            np.abs(

                actual["fraud_probability"].to_numpy()

                - expected[
                    "fraud_probability"
                ].to_numpy()
            )
        )
    )


def main():

    print("\nMLFLOW MODEL PACKAGING")
    print("=" * 65)

    model_hash = file_sha256(MODEL_PATH)

    record = json.loads(

        (
            REPORT_DIR

            / "experiments"

            / "production_model_run.json"

        ).read_text()
    )

    assert record["model_sha256"] == model_hash

    mlflow.set_tracking_uri(TRACKING_URI)

    client = mlflow.MlflowClient()

    original_run = client.get_run(
        record["run_id"]
    )

    assert original_run.info.status == "FINISHED"

    assert original_run.data.tags[
        "model_sha256"
    ] == model_hash

    print("PASS: Original model run verified")

    predictor = FraudPredictor(
        model_path=MODEL_PATH
    )

    reference = joblib.load(
        REFERENCE_PATH
    )

    assert reference["metadata"][
        "model_sha256"
    ] == model_hash

    # Select both predicted classes for verification.

    df = reference["data"]

    flagged = df[
        df["fraud_probability"] >= predictor.threshold
    ]

    unflagged = df[
        df["fraud_probability"] < predictor.threshold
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

    X = prepare_model_inputs(sample)

    expected = predictor.predict_batch(
        X
    ).reset_index(drop=True)

    expected = expected[[
        "fraud_probability",
        "is_fraud",
        "prediction"
    ]]

    # Create a signature without uploading
    # actual transaction examples.

    signature = infer_signature(
        X,
        expected
    )

    print("PASS: Model signature inferred")

    packages = [

        "mlflow",

        "numpy",

        "pandas",

        "scipy",

        "scikit-learn",

        "lightgbm",

        "joblib",

        "cloudpickle"
    ]

    requirements = [

        f"{package}=={version(package)}"

        for package in packages
    ]

    # Explicit source-code allowlist.

    source_files = [

        "__init__.py",

        "config.py",

        "feature_engineering.py",

        "preprocessing.py",

        "predictor.py"
    ]

    mlflow.set_experiment(
        EVALUATION_EXPERIMENT
    )

    with tempfile.TemporaryDirectory() as tmp:

        packaged_src = Path(tmp) / "src"

        packaged_src.mkdir()

        code_hashes = {}

        for filename in source_files:

            source = BASE_DIR / "src" / filename

            destination = packaged_src / filename

            if filename == "__init__.py" and not source.exists():

                destination.touch()

            else:

                shutil.copy2(
                    source,
                    destination
                )

            code_hashes[
                filename
            ] = file_sha256(destination)

        with mlflow.start_run(

            run_name="LightGBM-PyFunc-Packaging"

        ) as run:

            run_id = run.info.run_id

            mlflow.set_tags({

                "run_type":
                    "production_model_packaging",

                "training_executed": "false",

                "application_model_version":
                    str(predictor.model_version),

                "production_run_id":
                    record["run_id"],

                "model_sha256":
                    model_hash,

                "git_commit_at_packaging":
                    get_git_metadata()["commit"]
                    or "unknown"
            })

            mlflow.log_params({

                "threshold":
                    predictor.threshold,

                "verification_sample_size":
                    len(X),

                "raw_feature_count":
                    X.shape[1],

                "model_flavor":
                    "python_function"
            })

            mlflow.log_dict(

                code_hashes,

                "metadata/packaged_code_sha256.json"
            )

            model_info = mlflow.pyfunc.log_model(

                name="fraud_detector",

                python_model=str(

                    BASE_DIR

                    / "experiments"

                    / "pyfunc_model.py"
                ),

                artifacts={

                    "fraud_bundle":
                        str(MODEL_PATH)
                },

                code_paths=[
                    str(packaged_src)
                ],

                signature=signature,

                pip_requirements=requirements
            )

            model_uri = model_info.model_uri

            print("PASS: PyFunc model logged")

            print("Model URI:", model_uri)

            loaded = mlflow.pyfunc.load_model(
                model_uri
            )

            actual = loaded.predict(X)

            error = verify_parity(
                expected,
                actual
            )

            mlflow.log_metrics({

                "parity_max_score_error": error,

                "parity_class_match_rate": 1.0,

                "parity_samples": len(X)
            })

            print("PASS: Packaged model score parity")
            print("PASS: Packaged model class parity")
            print("Maximum score error:", error)

            assert file_sha256(MODEL_PATH) == model_hash

    # Register only after the packaging run
    # has finished and parity has passed.

    registered = mlflow.register_model(

        model_uri=model_uri,

        name=REGISTERED_MODEL_NAME
    )

    registered_version = str(
        registered.version
    )

    client.set_model_version_tag(

        REGISTERED_MODEL_NAME,

        registered_version,

        "application_model_version",

        str(predictor.model_version)
    )

    client.set_model_version_tag(

        REGISTERED_MODEL_NAME,

        registered_version,

        "model_sha256",

        model_hash
    )

    client.set_model_version_tag(

        REGISTERED_MODEL_NAME,

        registered_version,

        "verification_status",

        "candidate"
    )

    registered_uri = (

        f"models:/{REGISTERED_MODEL_NAME}/"

        f"{registered_version}"
    )

    registered_model = mlflow.pyfunc.load_model(
        registered_uri
    )

    registered_predictions = (
        registered_model.predict(X)
    )

    verify_parity(
        expected,
        registered_predictions
    )

    print("PASS: Registered model prediction parity")

    # Candidate alias does not affect FastAPI.

    client.set_registered_model_alias(

        REGISTERED_MODEL_NAME,

        "candidate",

        registered_version
    )

    output = (

        REPORT_DIR

        / "experiments"

        / "registered_model.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output.write_text(

        json.dumps({

            "registered_model_name":
                REGISTERED_MODEL_NAME,

            "registered_version":
                registered_version,

            "application_model_version":
                predictor.model_version,

            "model_uri":
                model_uri,

            "registered_uri":
                registered_uri,

            "packaging_run_id":
                run_id,

            "production_run_id":
                record["run_id"],

            "model_sha256":
                model_hash,

            "verification_sample_size":
                len(X),

            "maximum_score_error":
                error,

            "code_sha256":
                code_hashes

        }, indent=2)
    )

    print("\nMODEL REGISTRY DETAILS")
    print("=" * 65)

    print("Name:", REGISTERED_MODEL_NAME)

    print("Registry version:", registered_version)

    print("Application version:", predictor.model_version)

    print("Alias: candidate")

    print("Registered URI:", registered_uri)

    print("Verification samples:", len(X))

    print("Local record:", output)

    print("\nALL MODEL PACKAGING CHECKS PASSED")


if __name__ == "__main__":

    main()
