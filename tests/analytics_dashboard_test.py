import math
import numpy as np

from dashboard.api_client import FraudAPIClient

from dashboard.components.analytics_charts import (
    grouped_risk_chart,
    grouped_volume_chart,
    financial_exposure_chart,
    investigation_exposure_chart,
    temporal_heatmap,
    risk_segment_chart
)


def main():

    print("\nANALYTICS DASHBOARD TESTS")
    print("=" * 60)

    client = FraudAPIClient()

    before = client.analytics_summary()

    merchant = client.merchant_risk()
    channel = client.channel_risk()
    exposure = client.financial_exposure()
    temporal = client.temporal_risk()
    segments = client.risk_segments()

    assert merchant
    assert channel
    assert temporal
    assert segments

    # TEST 1: Merchant risk chart

    fig = grouped_risk_chart(
        merchant,
        "Merchant"
    )

    assert len(fig.data) > 0

    print("PASS: Merchant risk chart")

    # TEST 2: Channel risk chart

    fig = grouped_risk_chart(
        channel,
        "Channel"
    )

    assert len(fig.data) > 0

    print("PASS: Channel risk chart")

    # TEST 3: Transaction volume chart

    fig = grouped_volume_chart(
        merchant,
        "Merchant"
    )

    total = sum(
        int(value)
        for trace in fig.data
        for value in trace.y
    )

    assert total == before["total_predictions"]

    print("PASS: Transaction volume chart")

    # TEST 4: Financial exposure chart

    fig = financial_exposure_chart(exposure)

    total = sum(fig.data[0].values)

    assert math.isclose(
        total,
        exposure["total_amount_usd"],
        abs_tol=0.01
    )

    print("PASS: Financial exposure chart")

    # TEST 5: Investigation exposure chart

    fig = investigation_exposure_chart(exposure)

    amount = sum(
        float(value)
        for trace in fig.data
        for value in trace.y
    )

    assert math.isclose(
        amount,
        exposure["flagged_amount_usd"],
        abs_tol=0.01
    )

    print("PASS: Investigation exposure chart")

    # TEST 6: Heatmap dimensions

    fig = temporal_heatmap(temporal)

    matrix = np.asarray(
        fig.data[0].z,
        dtype=float
    )

    assert matrix.shape == (7, 24)

    print("PASS: Temporal heatmap dimensions")

    # TEST 7: Preserve missing heatmap cells

    sample = [{
        "day_of_week": 0,
        "hour": 12,
        "total_transactions": 5,
        "flagged_transactions": 2,
        "alert_rate_percent": 40.0
    }]

    fig = temporal_heatmap(sample)

    matrix = np.asarray(
        fig.data[0].z,
        dtype=float
    )

    assert matrix[0, 12] == 40.0

    assert np.isnan(matrix).sum() == 167

    print("PASS: Missing heatmap values preserved")

    # TEST 8: Heatmap metric selection

    for metric in [
        "alert_rate_percent",
        "total_transactions",
        "flagged_transactions"
    ]:

        fig = temporal_heatmap(
            temporal,
            metric
        )

        assert len(fig.data) == 1

    print("PASS: Heatmap metric selection")

    # TEST 9: Risk segmentation chart

    fig = risk_segment_chart(segments)

    count = sum(
        int(value)
        for trace in fig.data
        for value in trace.y
    )

    assert count == before["total_predictions"]

    print("PASS: Risk segmentation chart")

    # TEST 10: Read-only behaviour

    after = client.analytics_summary()

    assert before == after

    print("PASS: Read-only dashboard behaviour")

    print("\n" + "=" * 60)

    print("ALL 10 ANALYTICS DASHBOARD TESTS PASSED")

    print("=" * 60)


if __name__ == "__main__":
    main()
