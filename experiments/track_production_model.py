import tempfile
import math

from pathlib import Path
from datetime import datetime, timezone

import joblib
import mlflow

from src.config import (
    MODEL_PATH,
    INPUT_FEATURES,
    REPORT_DIR
)

from src.predictor import FraudPredictor

from monitoring.config import REFERENCE_PATH

from experiments.config import (
    TRACKING_URI,
    EVALUATION_EXPERIMENT
)

from experiments.utils import (
    file_sha256,
    make_json_safe,
    flatten_metrics,
    get_git_metadata,
    get_environment_metadata
)


def main():

    print("\nPRODUCTION MODEL EXPERIMENT TRACKING")
    print("=" * 65)

    if not MODEL_PATH.is_file():

        raise FileNotFoundError(MODEL_PATH)

    original_hash = file_sha256(MODEL_PATH)

    artifact = joblib.load(MODEL_PATH)

    predictor = FraudPredictor()

    model_info = predictor.get_model_info()

    hyperparameters = artifact["model"].get_params()

    evaluation = artifact.get("evaluation_metrics")

    metrics = flatten_metrics(evaluation)

    if not metrics:

        raise ValueError(
            "No numerical evaluation metrics found"
        )

    transformed_features = [

        str(name)

        for name in artifact[
            "preprocessor"
        ].get_feature_names_out()
    ]

    feature_config = {

        "raw_features": list(INPUT_FEATURES),

        "engineered_features": list(
            predictor.features
        ),

        "transformed_features":
            transformed_features,

        "categorical_features":
            artifact.get("cat_features"),

        "input_format":
            artifact.get("input_format"),

        "raw_feature_count":
            len(INPUT_FEATURES),

        "engineered_feature_count":
            len(predictor.features),

        "transformed_feature_count":
            len(transformed_features)
    }

    assert feature_config["raw_feature_count"] == 23

    assert feature_config[
        "engineered_feature_count"
    ] == 33

    assert feature_config[
        "transformed_feature_count"
    ] == 69

    git_metadata = get_git_metadata()

    environment = get_environment_metadata()

    parameters = {

        "model_name": predictor.model_name,

        "application_model_version":
            predictor.model_version,

        "threshold":
            float(predictor.threshold),

        "calibration_method":
            predictor.calibration_method,

        "raw_feature_count": 23,

        "engineered_feature_count": 33,

        "transformed_feature_count": 69,

        "false_negative_cost":
            artifact.get("cost_fn"),

        "false_positive_cost":
            artifact.get("cost_fp")
    }

    # Prefix model hyperparameters to prevent
    # naming collisions with application parameters.

    for key, value in hyperparameters.items():

        parameters[f"model.{key}"] = str(value)

    parameters = {

        key: str(value)

        for key, value in parameters.items()

        if value is not None
    }

    metadata = {

        "imported_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "run_type": "historical_model_import",

        "training_executed": False,

        "evaluation_recomputed": False,

        "metrics_source":
            "saved_production_model_artifact",

        "model_sha256": original_hash,

        "reference_sha256": (

            file_sha256(REFERENCE_PATH)

            if REFERENCE_PATH.exists()

            else None
        ),

        "model_info": model_info,

        "git_at_import": git_metadata,

        "environment_at_import": environment,

        "evaluation_notes": (

            "Historical saved metrics. Validation "
            "data was used during model selection. "
            "These results are not independently "
            "recomputed in this tracking run."
        )
    }

    print("PASS: Production model loaded")

    print("PASS: Hyperparameters extracted")

    print("PASS: Evaluation metrics extracted")

    print("PASS: Feature configuration verified")

    mlflow.set_tracking_uri(TRACKING_URI)

    experiment = mlflow.set_experiment(
        EVALUATION_EXPERIMENT
    )

    client = mlflow.MlflowClient()

    with mlflow.start_run(

        run_name=(
            "LightGBM-Production-"
            + str(predictor.model_version)
        )

    ) as run:

        run_id = run.info.run_id

        mlflow.set_tags({

            "project":
                "credit-card-fraud-detection",

            "run_type":
                "historical_model_import",

            "application_model_version":
                str(predictor.model_version),

            "training_executed": "false",

            "evaluation_recomputed": "false",

            "model_sha256": original_hash,

            "git_commit_at_import":
                git_metadata["commit"] or "unknown",

            "git_working_tree_dirty":
                str(git_metadata["working_tree_dirty"])
        })

        mlflow.log_params(parameters)

        mlflow.log_metrics(metrics)

        mlflow.log_dict(

            make_json_safe(evaluation),

            "metadata/evaluation_metrics.json"
        )

        mlflow.log_dict(

            make_json_safe(hyperparameters),

            "metadata/hyperparameters.json"
        )

        mlflow.log_dict(

            make_json_safe(feature_config),

            "metadata/feature_configuration.json"
        )

        mlflow.log_dict(

            make_json_safe(metadata),

            "metadata/reproducibility.json"
        )

        mlflow.log_artifact(

            str(MODEL_PATH),

            artifact_path="production_bundle"
        )

        # Upload only explicitly selected
        # environment snapshots.

        environment_dir = (
            REPORT_DIR / "environment"
        )

        for filename in [

            "before_mlflow.txt",

            "after_mlflow.txt"
        ]:

            path = environment_dir / filename

            if path.is_file():

                mlflow.log_artifact(

                    str(path),

                    artifact_path="environment"
                )

        print("PASS: MLflow parameters logged")

        print("PASS: MLflow metrics logged")

        print("PASS: Model artifact uploaded")

        print("PASS: Reproducibility metadata logged")

        # Verify persisted metadata.

        saved = client.get_run(run_id)

        for key, value in metrics.items():

            assert math.isclose(

                saved.data.metrics[key],

                value,

                rel_tol=1e-9,

                abs_tol=1e-12
            )

        for key, value in parameters.items():

            assert saved.data.params[key] == value

        print("PASS: Logged values verified")

        # Download the saved model and verify bytes.

        with tempfile.TemporaryDirectory() as tmp:

            downloaded = client.download_artifacts(

                run_id,

                f"production_bundle/{MODEL_PATH.name}",

                dst_path=tmp
            )

            assert file_sha256(
                downloaded
            ) == original_hash

        print("PASS: Uploaded model SHA-256 verified")

        assert file_sha256(
            MODEL_PATH
        ) == original_hash

        print("PASS: Original model remains unchanged")

    saved = client.get_run(run_id)

    assert saved.info.status == "FINISHED"

    print("PASS: MLflow run completed")

    # Preserve the run identifier for future
    # model packaging and registry integration.

    output_dir = REPORT_DIR / "experiments"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    run_file = (
        output_dir / "production_model_run.json"
    )

    import json

    run_file.write_text(

        json.dumps({

            "run_id": run_id,

            "experiment_id":
                experiment.experiment_id,

            "tracking_uri": TRACKING_URI,

            "model_version":
                predictor.model_version,

            "model_sha256": original_hash,

            "metric_count": len(metrics),

            "parameter_count": len(parameters)

        }, indent=2)
    )

    print("\nEXPERIMENT DETAILS")
    print("=" * 65)

    print("Experiment:", experiment.name)

    print("Experiment ID:", experiment.experiment_id)

    print("Run ID:", run_id)

    print("Parameters:", len(parameters))

    print("Metrics:", len(metrics))

    print("Run record:", run_file)

    print("\nACTUAL SAVED EVALUATION METRICS")
    print("=" * 65)

    for key, value in sorted(metrics.items()):

        print(f"{key:45s}: {value:.6f}")

    print("\nALL PRODUCTION MODEL TRACKING CHECKS PASSED")


if __name__ == "__main__":

    main()
