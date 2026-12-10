import pandas as pd

from dashboard.api_client import (
    FraudAPIClient,
    APIError
)

from dashboard.components.investigation_utils import (
    allowed_transitions,
    prepare_alerts,
    investigation_metrics
)


def main():

    print("\nINVESTIGATION DASHBOARD TESTS")
    print("=" * 60)

    # TEST 1: Open status

    assert allowed_transitions("OPEN") == (
        "UNDER_REVIEW",
    )

    print("PASS: Open alert transitions")

    # TEST 2: Under review

    assert set(
        allowed_transitions("UNDER_REVIEW")
    ) == {
        "CONFIRMED",
        "DISMISSED"
    }

    print("PASS: Review status transitions")

    # TEST 3: Closed alerts

    assert not allowed_transitions("CONFIRMED")
    assert not allowed_transitions("DISMISSED")

    print("PASS: Terminal status protection")

    # TEST 4: Investigation statistics

    summary = {
        "open_alerts": 30,
        "under_review_alerts": 20,
        "confirmed_alerts": 15,
        "dismissed_alerts": 35
    }

    metrics = investigation_metrics(summary)

    assert metrics["total"] == 100

    assert metrics["pending"] == 50

    assert metrics["resolved"] == 50

    assert metrics["resolution_rate"] == 50

    assert metrics["confirmation_rate"] == 30

    print("PASS: Investigation metrics")

    # TEST 5: Empty database statistics

    empty_summary = {
        key: 0
        for key in summary
    }

    metrics = investigation_metrics(
        empty_summary
    )

    assert metrics["total"] == 0

    assert metrics["resolution_rate"] == 0

    assert metrics["confirmation_rate"] is None

    print("PASS: Empty investigation metrics")

    # TEST 6: Empty records

    assert prepare_alerts([]).empty

    print("PASS: Empty alert handling")

    # LIVE READ-ONLY API TESTS

    client = FraudAPIClient()

    before = client.analytics_summary()

    records = client.investigation_queue(
        limit=100,
        sort_by="highest_score"
    )

    assert records, "No investigation records found"

    # TEST 7: Joined records

    for record in records:

        assert (
            record["alert"]["prediction_id"]
            == record["prediction"]["id"]
        )

        assert (
            record["prediction"]["transaction_id"]
            == record["transaction"]["id"]
        )

        assert record["prediction"]["is_fraud"] == 1

    print("PASS: Investigation join integrity")

    # TEST 8: Global sorting response

    scores = [
        record["prediction"]["fraud_probability"]
        for record in records
    ]

    assert scores == sorted(
        scores,
        reverse=True
    )

    print("PASS: Investigation score sorting")

    # TEST 9: Status filtering

    opened = client.investigation_queue(
        limit=25,
        status="OPEN"
    )

    assert len(opened) == min(
        25,
        before["open_alerts"]
    )

    assert all(
        record["alert"]["status"] == "OPEN"
        for record in opened
    )

    print("PASS: Investigation status filtering")

    # TEST 10: Pagination

    first_page = client.investigation_queue(
        limit=2,
        offset=0
    )

    second_page = client.investigation_queue(
        limit=2,
        offset=2
    )

    first_ids = {
        item["alert"]["id"]
        for item in first_page
    }

    second_ids = {
        item["alert"]["id"]
        for item in second_page
    }

    assert first_ids.isdisjoint(second_ids)

    print("PASS: Investigation pagination")

    # TEST 11: Individual alert lookup

    alert_id = records[0]["alert"]["id"]

    details = client.investigation_details(
        alert_id
    )

    assert details["alert"]["id"] == alert_id

    print("PASS: Investigation detail lookup")

    # TEST 12: Missing alert lookup

    try:

        client.investigation_details(-1)

    except APIError as exc:

        assert "404" in str(exc)

    else:

        raise AssertionError(
            "Invalid alert ID accepted"
        )

    print("PASS: Missing alert rejected")

    # TEST 13: DataFrame conversion

    df = prepare_alerts(records)

    assert len(df) == len(records)

    assert pd.api.types.is_numeric_dtype(
        df["amount_usd"]
    )

    assert df["fraud_score_percent"].between(
        0,
        100
    ).all()

    print("PASS: Investigation data preparation")

    # TEST 14: Read-only behaviour

    after = client.analytics_summary()

    for key in [
        "total_transactions",
        "total_predictions",
        "open_alerts",
        "under_review_alerts",
        "confirmed_alerts",
        "dismissed_alerts"
    ]:

        assert before[key] == after[key]

    print("PASS: Read-only database behaviour")

    print("\n" + "=" * 60)

    print("ALL 14 INVESTIGATION TESTS PASSED")

    print("=" * 60)


if __name__ == "__main__":
    main()
