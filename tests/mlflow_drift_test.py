import json
import math
import tempfile

from pathlib import Path

import mlflow

from src.config import REPORT_DIR, MODEL_PATH

from monitoring.config import REFERENCE_PATH

from experiments.config import (
    TRACKING_URI,
    MONITORING_EXPERIMENT
)

from experiments.utils import file_sha256

from experiments.track_drift import (
    REPORT_FILES,
    load_simulation_reports,
    extract_scenario_metrics
)


def main():

    print("\nMLFLOW DRIFT TRACKING VERIFICATION")
    print("=" * 70)

    record = json.loads(

        (
            REPORT_DIR

            / "experiments"

            / "drift_monitoring_run.json"

        ).read_text()
    )

    source = (

        REPORT_DIR

        / "monitoring"

        / record["source_simulation_id"]
    )

    payload, summary, features = (
        load_simulation_reports(source)
    )

    mlflow.set_tracking_uri(TRACKING_URI)

    client = mlflow.MlflowClient()

    parent_id = record["parent_run_id"]

    parent = client.get_run(parent_id)

    # TEST 1: Parent run

    assert parent.info.status == "FINISHED"

    experiment = client.get_experiment(
        parent.info.experiment_id
    )

    assert experiment.name == (
        MONITORING_EXPERIMENT
    )

    print("PASS: Parent monitoring run")

    # TEST 2: Historical experiment labels

    assert parent.data.tags["run_type"] == (
        "historical_drift_import"
    )

    assert parent.data.tags[
        "simulation_recomputed"
    ] == "false"

    print("PASS: Historical import correctly labeled")

    # TEST 3: Child run search

    children = client.search_runs(

        experiment_ids=[
            record["experiment_id"]
        ],

        filter_string=(

            "tags.mlflow.parentRunId = "

            f"'{parent_id}'"
        )
    )

    assert len(children) == 8

    print("PASS: All eight child runs")

    # TEST 4: Child identities

    child_ids = {

        run.info.run_id
        for run in children
    }

    assert child_ids == set(
        record["child_runs"].values()
    )

    assert all(

        run.info.status == "FINISHED"

        for run in children
    )

    print("PASS: Child run identities and status")

    # TEST 5: Production model linkage

    production_id = record[
        "production_run_id"
    ]

    production = client.get_run(
        production_id
    )

    assert production.info.status == "FINISHED"

    assert production.data.tags[
        "model_sha256"
    ] == record["model_sha256"]

    assert parent.data.tags[
        "production_run_id"
    ] == production_id

    assert all(

        run.data.tags[
            "production_run_id"
        ] == production_id

        for run in children
    )

    print("PASS: Production model linkage")

    # TEST 6: Parent aggregate metrics

    assert math.isclose(

        parent.data.metrics[
            "maximum_score_psi"
        ],

        summary["score_psi"].max(),

        abs_tol=1e-12,

        rel_tol=1e-9
    )

    assert math.isclose(

        parent.data.metrics[
            "maximum_alert_rate_change_pp"
        ],

        summary[
            "alert_rate_change_pp"
        ].max(),

        abs_tol=1e-12,

        rel_tol=1e-9
    )

    print("PASS: Parent aggregate metrics")

    # TEST 7: All scenario metrics

    for report in payload["reports"]:

        scenario = report["scenario"]

        child_id = record[
            "child_runs"
        ][scenario]

        run = client.get_run(child_id)

        expected = extract_scenario_metrics(
            report
        )

        for key, value in expected.items():

            assert math.isclose(

                run.data.metrics[key],

                value,

                abs_tol=1e-12,

                rel_tol=1e-9
            ), f"{scenario}: {key}"

    print("PASS: All scenario-level and feature metrics")

    # TEST 8: Scenario configuration

    for report in payload["reports"]:

        run = client.get_run(

            record["child_runs"][
                report["scenario"]
            ]
        )

        assert run.data.params[
            "current_size"
        ] == str(report["current_size"])

        assert run.data.params[
            "reference_size"
        ] == str(report["reference_size"])

        assert run.data.params[
            "random_state"
        ] == str(report["random_state"])

    print("PASS: Scenario configuration")

    # TEST 9: Artificial prediction drift label

    artificial = client.get_run(

        record["child_runs"][
            "prediction_drift"
        ]
    )

    assert artificial.data.tags[
        "score_source"
    ] == "artificial_score_shift"

    print("PASS: Artificial score drift distinguished")

    with tempfile.TemporaryDirectory() as tmp:

        # TEST 10: Parent artifacts

        for filename in REPORT_FILES:

            downloaded = (
                client.download_artifacts(

                    parent_id,

                    f"reports/{filename}",

                    dst_path=tmp
                )
            )

            assert file_sha256(downloaded) == (

                record["report_sha256"][filename]
            )

        print("PASS: All six parent report hashes")

        # TEST 11: Child artifacts

        for report in payload["reports"]:

            scenario = report["scenario"]

            child_id = record[
                "child_runs"
            ][scenario]

            child_directory = (
                Path(tmp) / scenario
            )

            child_directory.mkdir(
                exist_ok=True
            )

            downloaded = (
                client.download_artifacts(

                    child_id,

                    "scenario_report.json",

                    dst_path=str(child_directory)
                )
            )

            actual = json.loads(
                Path(downloaded).read_text()
            )

            assert actual == report

            csv_path = client.download_artifacts(

                child_id,

                "feature_drift.csv",

                dst_path=str(child_directory)
            )

            assert Path(csv_path).stat().st_size > 0

        print("PASS: All eight scenario report artifacts")

    # TEST 12: Original report integrity

    for filename, expected in record[
        "report_sha256"
    ].items():

        assert file_sha256(
            source / filename
        ) == expected

    print("PASS: Original simulation reports unchanged")

    # TEST 13: Model and reference integrity

    assert file_sha256(MODEL_PATH) == (

        record["model_sha256"]
    )

    assert file_sha256(REFERENCE_PATH) == (

        record["reference_sha256_at_import"]
    )

    print("PASS: Model and reference artifacts unchanged")

    # TEST 14: Complete feature tracking

    for run in children:

        psi_metrics = [

            key

            for key in run.data.metrics

            if key.startswith("psi.")
        ]

        assert len(psi_metrics) == 24

    print("PASS: All 192 feature-level PSI measurements")

    print("\n" + "=" * 70)

    print("ALL 14 MLFLOW DRIFT TRACKING TESTS PASSED")

    print("=" * 70)


if __name__ == "__main__":

    main()
