import math
import tempfile
from pathlib import Path

import mlflow

from experiments.config import (
    TRACKING_URI,
    SMOKE_EXPERIMENT
)


def main():

    print("\nMLFLOW SYSTEM VERIFICATION")
    print("=" * 65)

    mlflow.set_tracking_uri(
        TRACKING_URI
    )

    client = mlflow.MlflowClient()

    print("PASS: Tracking client initialized")

    experiment = mlflow.set_experiment(
        SMOKE_EXPERIMENT
    )

    print("PASS: Verification experiment available")

    with mlflow.start_run(

        run_name="tracking_smoke_test"

    ) as run:

        run_id = run.info.run_id

        mlflow.set_tags({

            "run_type": "smoke_test",

            "project": "credit-card-fraud-detection",

            "model_evaluation": "false"
        })

        mlflow.log_params({

            "test_name": "mlflow_connectivity",

            "random_state": 42
        })

        mlflow.log_metrics({

            "test_success": 1.0,

            "test_value": 0.125
        })

        mlflow.log_dict(

            {
                "status": "passed",
                "purpose": "tracking verification",
                "real_model_metrics": False
            },

            "verification.json"
        )

        print("PASS: Parameters logged")

        print("PASS: Metrics logged")

        print("PASS: JSON artifact logged")

        print("PASS: Tags logged")

    # Retrieve the saved run from MLflow.

    saved = client.get_run(run_id)

    assert saved.info.status == "FINISHED"

    print("PASS: Run completed successfully")

    assert (
        saved.data.params["random_state"]
        == "42"
    )

    assert math.isclose(

        saved.data.metrics["test_value"],

        0.125
    )

    assert (
        saved.data.tags["run_type"]
        == "smoke_test"
    )

    print("PASS: Parameters and metrics retrieved")

    # Verify uploaded artifact.

    artifacts = client.list_artifacts(run_id)

    assert any(

        item.path == "verification.json"

        for item in artifacts
    )

    with tempfile.TemporaryDirectory() as tmp:

        downloaded = client.download_artifacts(

            run_id,

            "verification.json",

            dst_path=tmp
        )

        assert Path(downloaded).is_file()

        assert Path(downloaded).stat().st_size > 0

    print("PASS: Artifact download verified")

    print("\nEXPERIMENT DETAILS")
    print("=" * 65)

    print("Experiment:", experiment.name)

    print("Experiment ID:", experiment.experiment_id)

    print("Run ID:", run_id)

    print("Tracking URI:", TRACKING_URI)

    print("\nALL MLFLOW SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
