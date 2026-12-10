import json

from datetime import datetime, timezone

import pandas as pd

from src.config import REPORT_DIR
from src.predictor import FraudPredictor

from monitoring.reference_manager import (
    ReferenceManager
)

from monitoring.simulator import (
    DriftSimulator,
    SCENARIOS
)


def main():

    print("\nCONTROLLED DRIFT SIMULATIONS")
    print("=" * 70)

    predictor = FraudPredictor()

    manager = ReferenceManager(
        predictor
    )

    simulator = DriftSimulator(

        manager.get_data(),

        predictor
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    output_dir = (

        REPORT_DIR

        / "monitoring"

        / timestamp
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    reports = []

    summary = []

    feature_records = []

    for scenario in SCENARIOS:

        print(f"\nRunning: {scenario}")

        report = simulator.run(

            scenario,

            sample_size=2000
        )

        reports.append(report)

        top_feature = report["features"][0]

        row = {

            "scenario": scenario,

            "sample_size": report["current_size"],

            "stable_count": report["stable_count"],

            "moderate_count": report["moderate_count"],

            "significant_count":
                report["significant_count"],

            "highest_drift_feature":
                top_feature["feature"],

            "highest_psi":
                top_feature["psi"],

            "score_psi":
                report["score_psi"],

            "score_drift_status":
                report["score_drift_status"],

            "reference_alert_rate":
                report["reference_alert_rate_percent"],

            "current_alert_rate":
                report["current_alert_rate_percent"],

            "alert_rate_change_pp":
                report["alert_rate_change_pp"],

            "score_source":
                report["score_source"]
        }

        summary.append(row)

        for feature in report["features"]:

            feature_records.append({

                "scenario": scenario,

                "feature": feature["feature"],

                "feature_type":
                    feature["feature_type"],

                "psi": feature["psi"],

                "ks_statistic":
                    feature["ks_statistic"],

                "status": feature["status"]
            })

        print(
            "Stable:",
            report["stable_count"]
        )

        print(
            "Moderate:",
            report["moderate_count"]
        )

        print(
            "Significant:",
            report["significant_count"]
        )

        print(
            "Highest drift:",
            top_feature["feature"],
            f"({top_feature['psi']:.6f})"
        )

        print(
            "Score PSI:",
            f"{report['score_psi']:.6f}"
        )

        print(
            "Alert rate change:",
            f"{report['alert_rate_change_pp']:+.4f} pp"
        )

    # Save scenario-level summary.

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(

        output_dir / "simulation_summary.csv",

        index=False
    )

    # Save all feature-level drift results.

    pd.DataFrame(feature_records).to_csv(

        output_dir / "feature_drift_results.csv",

        index=False
    )

    # Save complete experimental metadata.

    payload = {

        "simulation": True,

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "reference_metadata":
            manager.get_metadata(),

        "reports": reports
    }

    with open(

        output_dir / "simulation_reports.json",

        "w"

    ) as f:

        json.dump(

            payload,

            f,

            indent=2,

            allow_nan=False
        )

    print("\nSIMULATION SUMMARY")
    print("=" * 70)

    print(

        summary_df[[

            "scenario",

            "stable_count",

            "moderate_count",

            "significant_count",

            "score_psi",

            "alert_rate_change_pp"

        ]].to_string(index=False)
    )

    print("\nReports saved to:")

    print(output_dir)

    print("\nALL 8 DRIFT SIMULATIONS COMPLETED")


if __name__ == "__main__":

    main()
