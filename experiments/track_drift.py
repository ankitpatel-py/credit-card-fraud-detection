import json
import math
import tempfile

from pathlib import Path
from datetime import datetime, timezone

import mlflow
import pandas as pd

from src.config import MODEL_PATH, REPORT_DIR

from monitoring.config import REFERENCE_PATH

from monitoring.simulator import SCENARIOS

from monitoring.plot_simulations import (
    get_latest_run
)

from experiments.config import (
    TRACKING_URI,
    MONITORING_EXPERIMENT
)

from experiments.utils import (
    file_sha256,
    make_json_safe,
    get_git_metadata,
    get_environment_metadata
)


REPORT_FILES = [

    "simulation_summary.csv",

    "feature_drift_results.csv",

    "simulation_reports.json",

    "drift_simulation_heatmap.png",

    "prediction_score_drift.png",

    "alert_rate_change.png"
]


# ==========================================
# LOAD AND VALIDATE REPORTS
# ==========================================

def load_simulation_reports(directory):

    for filename in REPORT_FILES:

        path = directory / filename

        if not path.is_file():

            raise FileNotFoundError(path)

        if path.stat().st_size == 0:

            raise ValueError(
                f"Empty report: {filename}"
            )

    payload = json.loads(

        (
            directory / "simulation_reports.json"
        ).read_text()
    )

    summary = pd.read_csv(

        directory / "simulation_summary.csv"
    )

    features = pd.read_csv(

        directory / "feature_drift_results.csv"
    )

    reports = payload["reports"]

    assert payload["simulation"] is True

    assert len(reports) == 8

    assert len(summary) == 8

    assert len(features) == 192

    assert set(summary["scenario"]) == set(SCENARIOS)

    assert set(features["scenario"]) == set(SCENARIOS)

    assert {
        report["scenario"]
        for report in reports
    } == set(SCENARIOS)

    assert not features.duplicated(

        subset=["scenario", "feature"]

    ).any()

    for report in reports:

        assert report["simulation"] is True

        assert report["feature_count"] == 24

        assert len(report["features"]) == 24

        assert (

            report["stable_count"]

            + report["moderate_count"]

            + report["significant_count"]

            == 24
        )

        assert math.isfinite(
            report["score_psi"]
        )

        row = summary.loc[

            summary["scenario"]
            == report["scenario"]

        ].iloc[0]

        assert math.isclose(

            row["score_psi"],

            report["score_psi"],

            rel_tol=1e-9,

            abs_tol=1e-12
        )

        assert math.isclose(

            row["alert_rate_change_pp"],

            report["alert_rate_change_pp"],

            rel_tol=1e-9,

            abs_tol=1e-12
        )

        assert row["significant_count"] == (
            report["significant_count"]
        )

        csv_features = features.loc[

            features["scenario"]
            == report["scenario"]

        ].set_index("feature")

        for item in report["features"]:

            assert math.isclose(

                csv_features.loc[
                    item["feature"], "psi"
                ],

                item["psi"],

                rel_tol=1e-9,

                abs_tol=1e-12
            )

    return payload, summary, features


# ==========================================
# EXTRACT SCENARIO METRICS
# ==========================================

def extract_scenario_metrics(report):

    metrics = {

        "stable_count":
            report["stable_count"],

        "moderate_count":
            report["moderate_count"],

        "significant_count":
            report["significant_count"],

        "score_psi":
            report["score_psi"],

        "reference_alert_rate_percent":
            report["reference_alert_rate_percent"],

        "current_alert_rate_percent":
            report["current_alert_rate_percent"],

        "alert_rate_change_pp":
            report["alert_rate_change_pp"],

        "highest_feature_psi":
            max(
                item["psi"]
                for item in report["features"]
            )
    }

    # Track individual feature statistics.

    for item in report["features"]:

        feature = item["feature"]

        metrics[f"psi.{feature}"] = (
            item["psi"]
        )

        if item["ks_statistic"] is not None:

            metrics[f"ks.{feature}"] = (
                item["ks_statistic"]
            )

    return {

        key: float(value)

        for key, value in metrics.items()
    }


# ==========================================
# LOG A SINGLE SCENARIO
# ==========================================

def log_scenario(
    report,
    production_run_id,
    source_id
):

    scenario = report["scenario"]

    metrics = extract_scenario_metrics(
        report
    )

    with mlflow.start_run(

        run_name=scenario,

        nested=True

    ) as child:

        child_id = child.info.run_id

        mlflow.set_tags({

            "run_type":
                "historical_drift_scenario",

            "simulation": "true",

            "simulation_recomputed": "false",

            "production_run_id":
                production_run_id,

            "source_simulation_id":
                source_id,

            "scenario": scenario,

            "score_source":
                report["score_source"],

            "score_drift_status":
                report["score_drift_status"]
        })

        mlflow.log_params({

            "scenario": scenario,

            "description":
                report["description"],

            "model_version":
                report["model_version"],

            "random_state":
                report["random_state"],

            "threshold":
                report["threshold"],

            "reference_size":
                report["reference_size"],

            "current_size":
                report["current_size"],

            "feature_count":
                report["feature_count"]
        })

        mlflow.log_metrics(metrics)

        mlflow.log_dict(

            make_json_safe(report),

            "scenario_report.json"
        )

        table = pd.DataFrame(
            report["features"]
        )

        columns = [

            "feature",

            "feature_type",

            "psi",

            "ks_statistic",

            "status"
        ]

        with tempfile.TemporaryDirectory() as tmp:

            path = (
                Path(tmp) / "feature_drift.csv"
            )

            table[columns].to_csv(

                path,

                index=False
            )

            mlflow.log_artifact(str(path))

    print(

        f"PASS: {scenario:24s} "

        f"Score PSI={report['score_psi']:.6f}"
    )

    return child_id


# ==========================================
# MAIN IMPORT WORKFLOW
# ==========================================

def main():

    print("\nMLFLOW DRIFT EXPERIMENT TRACKING")
    print("=" * 70)

    source_dir = get_latest_run()

    payload, summary, features = (
        load_simulation_reports(source_dir)
    )

    print("PASS: Original reports validated")

    print("Source:", source_dir.name)

    model_hash = file_sha256(MODEL_PATH)

    reference_hash = file_sha256(
        REFERENCE_PATH
    )

    metadata = payload["reference_metadata"]

    assert metadata["model_sha256"] == model_hash

    # Link to the imported production model.

    production_record = json.loads(

        (
            REPORT_DIR

            / "experiments"

            / "production_model_run.json"
        ).read_text()
    )

    assert production_record[
        "model_sha256"
    ] == model_hash

    production_run_id = (
        production_record["run_id"]
    )

    mlflow.set_tracking_uri(TRACKING_URI)

    client = mlflow.MlflowClient()

    production_run = client.get_run(
        production_run_id
    )

    assert production_run.info.status == "FINISHED"

    assert production_run.data.tags[
        "model_sha256"
    ] == model_hash

    print("PASS: Production model linkage")

    experiment = mlflow.set_experiment(

        MONITORING_EXPERIMENT
    )

    # Record original report file hashes.

    report_hashes = {

        filename: file_sha256(
            source_dir / filename
        )

        for filename in REPORT_FILES
    }

    child_runs = {}

    with mlflow.start_run(

        run_name=(
            "Controlled-Drift-" + source_dir.name
        )

    ) as parent:

        parent_id = parent.info.run_id

        mlflow.set_tags({

            "project":
                "credit-card-fraud-detection",

            "run_type":
                "historical_drift_import",

            "simulation": "true",

            "simulation_recomputed": "false",

            "production_run_id":
                production_run_id,

            "model_sha256":
                model_hash,

            "source_simulation_id":
                source_dir.name
        })

        mlflow.log_params({

            "scenario_count": 8,

            "feature_count": 24,

            "reference_size":
                metadata["sample_size"],

            "model_version":
                metadata["model_version"],

            "threshold":
                metadata["threshold"],

            "psi_warning_threshold": 0.10,

            "psi_significant_threshold": 0.25
        })

        mlflow.log_metrics({

            "maximum_score_psi":

                float(
                    summary["score_psi"].max()
                ),

            "maximum_alert_rate_change_pp":

                float(
                    summary[
                        "alert_rate_change_pp"
                    ].max()
                ),

            "maximum_significant_count":

                float(
                    summary[
                        "significant_count"
                    ].max()
                ),

            "scenario_count": 8
        })

        # Preserve original files byte-for-byte.

        for filename in REPORT_FILES:

            mlflow.log_artifact(

                str(source_dir / filename),

                artifact_path="reports"
            )

        mlflow.log_dict(

            report_hashes,

            "metadata/report_sha256.json"
        )

        mlflow.log_dict(

            make_json_safe(metadata),

            "metadata/reference_metadata.json"
        )

        mlflow.log_dict(

            make_json_safe({

                "imported_at": datetime.now(
                    timezone.utc
                ).isoformat(),

                "original_generated_at":
                    payload["generated_at"],

                "source_simulation_id":
                    source_dir.name,

                "production_run_id":
                    production_run_id,

                "model_sha256":
                    model_hash,

                "reference_sha256_at_import":
                    reference_hash,

                "git_at_import":
                    get_git_metadata(),

                "environment_at_import":
                    get_environment_metadata()
            }),

            "metadata/reproducibility.json"
        )

        print("PASS: Parent metadata logged")
        print("PASS: All six original artifacts uploaded")

        # Create one child run per scenario.

        for report in payload["reports"]:

            scenario = report["scenario"]

            child_runs[scenario] = log_scenario(

                report,

                production_run_id,

                source_dir.name
            )

        # Verify the uploaded original reports.

        with tempfile.TemporaryDirectory() as tmp:

            for filename, expected in report_hashes.items():

                downloaded = client.download_artifacts(

                    parent_id,

                    f"reports/{filename}",

                    dst_path=tmp
                )

                assert file_sha256(
                    downloaded
                ) == expected

        print("PASS: Uploaded report hashes verified")

    assert client.get_run(
        parent_id
    ).info.status == "FINISHED"

    assert len(child_runs) == 8

    for child_id in child_runs.values():

        child = client.get_run(child_id)

        assert child.info.status == "FINISHED"

        assert child.data.tags[
            "mlflow.parentRunId"
        ] == parent_id

    print("PASS: All parent-child relationships verified")

    # Ensure production artifacts are unchanged.

    assert file_sha256(MODEL_PATH) == model_hash

    assert file_sha256(
        REFERENCE_PATH
    ) == reference_hash

    for filename, expected in report_hashes.items():

        assert file_sha256(
            source_dir / filename
        ) == expected

    print("PASS: Original artifacts unchanged")

    # Save the run IDs for later verification.

    output_dir = REPORT_DIR / "experiments"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output = (

        output_dir / "drift_monitoring_run.json"
    )

    output.write_text(

        json.dumps({

            "experiment_id":
                experiment.experiment_id,

            "parent_run_id":
                parent_id,

            "child_runs":
                child_runs,

            "production_run_id":
                production_run_id,

            "source_simulation_id":
                source_dir.name,

            "model_sha256":
                model_hash,

            "reference_sha256_at_import":
                reference_hash,

            "report_sha256":
                report_hashes

        }, indent=2)
    )

    print("\nEXPERIMENT DETAILS")
    print("=" * 70)

    print("Experiment:", experiment.name)

    print("Parent run:", parent_id)

    print("Child runs:", len(child_runs))

    print("Total runs:", len(child_runs) + 1)

    print("Run record:", output)

    print("\nALL DRIFT TRACKING CHECKS PASSED")


if __name__ == "__main__":

    main()
