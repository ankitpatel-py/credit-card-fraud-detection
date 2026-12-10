import json
import math
import tempfile

from pathlib import Path

import joblib
import mlflow

from src.config import (
    MODEL_PATH,
    REPORT_DIR,
    INPUT_FEATURES
)

from src.predictor import FraudPredictor

from experiments.config import TRACKING_URI

from experiments.utils import (
    file_sha256,
    flatten_metrics
)


def main():

    print("\nMLFLOW PRODUCTION TRACKING TESTS")
    print("=" * 65)

    record_path = (

        REPORT_DIR

        / "experiments"

        / "production_model_run.json"
    )

    record = json.loads(
        record_path.read_text()
    )

    run_id = record["run_id"]

    mlflow.set_tracking_uri(TRACKING_URI)

    client = mlflow.MlflowClient()

    run = client.get_run(run_id)

    artifact = joblib.load(MODEL_PATH)

    predictor = FraudPredictor()

    # TEST 1

    assert run.info.status == "FINISHED"

    print("PASS: Production run exists and completed")

    # TEST 2

    assert run.data.tags["run_type"] == (
        "historical_model_import"
    )

    assert run.data.tags[
        "training_executed"
    ] == "false"

    print("PASS: Historical import correctly labeled")

    # TEST 3

    assert run.data.params["model_name"] == (
        predictor.model_name
    )

    assert run.data.params[
        "application_model_version"
    ] == str(predictor.model_version)

    print("PASS: Model identity")

    # TEST 4

    threshold = float(
        run.data.params["threshold"]
    )

    assert math.isclose(

        threshold,

        predictor.threshold,

        abs_tol=1e-12,

        rel_tol=0
    )

    print("PASS: Production threshold")

    # TEST 5

    expected_metrics = flatten_metrics(

        artifact["evaluation_metrics"]
    )

    assert expected_metrics

    for key, value in expected_metrics.items():

        assert math.isclose(

            run.data.metrics[key],

            value,

            abs_tol=1e-12,

            rel_tol=1e-9
        )

    print("PASS: All saved evaluation metrics")

    # TEST 6

    for key, value in artifact[
        "model"
    ].get_params().items():

        assert run.data.params[
            f"model.{key}"
        ] == str(value)

    print("PASS: Model hyperparameters")

    with tempfile.TemporaryDirectory() as tmp:

        def download(name):

            return Path(

                client.download_artifacts(

                    run_id,

                    name,

                    dst_path=tmp
                )
            )

        # TEST 7

        feature_config = json.loads(

            download(
                "metadata/feature_configuration.json"
            ).read_text()
        )

        assert feature_config[
            "raw_features"
        ] == list(INPUT_FEATURES)

        assert feature_config[
            "engineered_features"
        ] == list(predictor.features)

        assert feature_config[
            "transformed_feature_count"
        ] == 69

        print("PASS: Complete feature configuration")

        # TEST 8

        metadata = json.loads(

            download(
                "metadata/reproducibility.json"
            ).read_text()
        )

        assert metadata["model_sha256"] == (

            file_sha256(MODEL_PATH)
        )

        assert "git_at_import" in metadata

        assert "environment_at_import" in metadata

        print("PASS: Reproducibility metadata")

        # TEST 9

        model_file = download(

            f"production_bundle/{MODEL_PATH.name}"
        )

        assert file_sha256(model_file) == (

            file_sha256(MODEL_PATH)
        )

        print("PASS: Uploaded model artifact integrity")

        # TEST 10

        for filename in [

            "before_mlflow.txt",

            "after_mlflow.txt"
        ]:

            path = download(
                f"environment/{filename}"
            )

            assert path.is_file()

            assert path.stat().st_size > 0

        print("PASS: Environment snapshots stored")

    # TEST 11

    assert record["model_sha256"] == (

        file_sha256(MODEL_PATH)
    )

    print("PASS: Original production model unchanged")

    # TEST 12

    assert record["metric_count"] == len(
        expected_metrics
    )

    assert record["experiment_id"] == (
        run.info.experiment_id
    )

    print("PASS: Local run identifier record")

    print("\n" + "=" * 65)

    print("ALL 12 MLFLOW TRACKING TESTS PASSED")

    print("=" * 65)


if __name__ == "__main__":

    main()
