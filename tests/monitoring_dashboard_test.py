import json
import math

import numpy as np

from dashboard.api_client import FraudAPIClient

from dashboard.components.monitoring_charts import (

    drift_ranking_chart,

    severity_chart,

    distribution_chart,

    alert_rate_chart
)

from dashboard.views.model_monitoring import (

    prepare_feature_table,

    format_number
)


def main():

    print("\nMONITORING DASHBOARD TESTS")
    print("=" * 65)

    client = FraudAPIClient()

    before = client.analytics_summary()

    # TEST 1: Monitoring health

    health = client.monitoring_health()

    assert health["status"] == "healthy"

    assert health["model_compatible"] is True

    print("PASS: Monitoring API client")

    # TEST 2: Reference metadata

    metadata = client.monitoring_reference()

    assert metadata["sample_size"] == 10000

    assert len(metadata["model_sha256"]) == 64

    print("PASS: Reference metadata integration")

    # TEST 3: Drift report

    report = client.monitoring_drift(
        sample_size=1000
    )

    features = report["features"]

    assert len(features) == 24

    print("PASS: All 24 distributions available")

    # TEST 4: PSI ranking chart

    fig = drift_ranking_chart(

        features,

        top_n=15
    )

    actual = [

        float(value)

        for trace in fig.data

        for value in trace.x
    ]

    expected = sorted(

        [

            item["psi"]

            for item in features
        ],

        reverse=True

    )[:15]

    np.testing.assert_allclose(

        sorted(actual, reverse=True),

        expected
    )

    print("PASS: PSI ranking chart")

    # TEST 5: PSI threshold lines

    thresholds = sorted([

        float(shape.x0)

        for shape in fig.layout.shapes

        if shape.x0 == shape.x1
    ])

    np.testing.assert_allclose(

        thresholds,

        [0.10, 0.25]
    )

    print("PASS: PSI threshold indicators")

    # TEST 6: Severity distribution

    fig = severity_chart(report)

    assert sum(
        fig.data[0].values
    ) == 24

    print("PASS: Drift severity chart")

    # TEST 7: Numerical distributions

    numerical = next(

        item for item in features

        if item["feature_type"] == "numerical"
    )

    fig = distribution_chart(numerical)

    assert len(fig.data) == 2

    for trace in fig.data:

        assert math.isclose(

            sum(trace.y),

            100,

            abs_tol=1e-6
        )

    print("PASS: Numerical distribution chart")

    # TEST 8: Categorical distributions

    categorical = next(

        item for item in features

        if item["feature_type"] == "categorical"
    )

    fig = distribution_chart(categorical)

    assert len(fig.data) == 2

    for trace in fig.data:

        assert math.isclose(

            sum(trace.y),

            100,

            abs_tol=1e-6
        )

    print("PASS: Categorical distribution chart")

    # TEST 9: Prediction alert rates

    prediction = report["prediction_drift"]

    fig = alert_rate_chart(prediction)

    np.testing.assert_allclose(

        list(fig.data[0].y),

        [

            prediction[
                "reference_alert_rate_percent"
            ],

            prediction[
                "current_alert_rate_percent"
            ]
        ]
    )

    print("PASS: Prediction alert rate chart")

    # TEST 10: Feature severity filtering

    for status in [

        "STABLE",

        "MODERATE",

        "SIGNIFICANT"
    ]:

        filtered = [

            item for item in features

            if item["status"] == status
        ]

        if filtered:

            fig = drift_ranking_chart(

                filtered,

                top_n=24
            )

            count = sum(

                len(trace.x)

                for trace in fig.data
            )

            assert count == len(filtered)

    print("PASS: Severity-filtered charts")

    # TEST 11: Feature table

    table = prepare_feature_table(features)

    assert len(table) == 24

    assert table["feature"].is_unique

    assert "psi" in table.columns

    assert "ks_statistic" in table.columns

    print("PASS: Monitoring feature table")

    # TEST 12: Missing statistic handling

    assert format_number(None) == "N/A"

    assert format_number(0.125) == "0.1250"

    print("PASS: Missing statistic formatting")

    # TEST 13: CSV serialization

    csv = table.to_csv(
        index=False
    )

    assert len(csv.splitlines()) == 25

    print("PASS: Drift CSV serialization")

    # TEST 14: Complete JSON report

    encoded = json.dumps(

        report,

        allow_nan=False
    )

    decoded = json.loads(encoded)

    assert decoded["feature_count"] == 24

    assert decoded["current_size"] == (

        report["current_size"]
    )

    print("PASS: JSON report serialization")

    # TEST 15: Database integrity

    after = client.analytics_summary()

    assert before == after

    print("PASS: Read-only dashboard behaviour")

    print("\nACTUAL MONITORING RESULTS")
    print("=" * 65)

    for key in [

        "reference_size",

        "current_size",

        "stable_count",

        "moderate_count",

        "significant_count",

        "overall_status"
    ]:

        print(f"{key:30s}: {report[key]}")

    print("\nPREDICTION DRIFT")

    for key, value in prediction.items():

        print(f"{key:35s}: {value}")

    print("\nTOP 10 DRIFTED FEATURES")
    print("=" * 65)

    for item in features[:10]:

        print(

            f"{item['feature']:32s}"

            f"{item['psi']:10.6f}  "

            f"{item['status']}"
        )

    print("\n" + "=" * 65)

    print("ALL 15 MONITORING DASHBOARD TESTS PASSED")

    print("=" * 65)


if __name__ == "__main__":
    main()
