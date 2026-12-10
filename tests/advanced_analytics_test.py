import math
import requests


BASE_URL = "http://127.0.0.1:8001"


def get(endpoint):

    response = requests.get(
        BASE_URL + endpoint,
        timeout=30
    )

    response.raise_for_status()

    return response.json()


def close(a, b):

    return math.isclose(
        float(a),
        float(b),
        abs_tol=0.01,
        rel_tol=1e-9
    )


def main():

    print("\nADVANCED ANALYTICS TESTS")
    print("=" * 60)

    before = get("/analytics/summary")

    merchant = get("/analytics/merchant-risk")

    channel = get("/analytics/channel-risk")

    exposure = get("/analytics/financial-exposure")

    temporal = get("/analytics/temporal-risk")

    segments = get("/analytics/risk-segments")

    total = before["total_predictions"]

    flagged = before["fraud_predictions"]

    # TEST 1: Merchant totals

    assert sum(
        row["total_transactions"]
        for row in merchant
    ) == total

    print("PASS: Merchant transaction totals")

    # TEST 2: Merchant flagged counts

    assert sum(
        row["flagged_transactions"]
        for row in merchant
    ) == flagged

    print("PASS: Merchant flagged totals")

    # TEST 3: Channel totals

    assert sum(
        row["total_transactions"]
        for row in channel
    ) == total

    assert sum(
        row["flagged_transactions"]
        for row in channel
    ) == flagged

    print("PASS: Channel aggregation")

    # TEST 4: Alert rate calculations

    for row in merchant + channel + temporal + segments:

        expected = (
            row["flagged_transactions"]
            / row["total_transactions"] * 100
        )

        assert close(
            expected,
            row["alert_rate_percent"]
        )

        assert 0 <= row["alert_rate_percent"] <= 100

    print("PASS: Alert rate calculations")

    # TEST 5: Financial totals

    assert exposure["total_transactions"] == total

    assert exposure["flagged_transactions"] == flagged

    assert close(
        exposure["total_amount_usd"],
        sum(
            row["total_amount_usd"]
            for row in merchant
        )
    )

    assert close(
        exposure["flagged_amount_usd"],
        sum(
            row["flagged_amount_usd"]
            for row in channel
        )
    )

    print("PASS: Financial aggregation")

    # TEST 6: Exposure ratio

    amount = exposure["total_amount_usd"]

    expected = (
        exposure["flagged_amount_usd"]
        / amount * 100
        if amount else 0
    )

    assert close(
        exposure["exposure_ratio_percent"],
        expected
    )

    print("PASS: Financial exposure ratio")

    # TEST 7: Investigation exposure

    assert close(

        exposure["flagged_amount_usd"],

        exposure["pending_amount_usd"]
        + exposure["confirmed_amount_usd"]
        + exposure["dismissed_amount_usd"]
    )

    print("PASS: Investigation exposure breakdown")

    # TEST 8: Temporal integrity

    assert sum(
        row["total_transactions"]
        for row in temporal
    ) == total

    assert sum(
        row["flagged_transactions"]
        for row in temporal
    ) == flagged

    for row in temporal:

        assert 0 <= row["hour"] <= 23

        assert 0 <= row["day_of_week"] <= 6

    print("PASS: Temporal risk aggregation")

    # TEST 9: Risk segmentation

    assert sum(
        row["total_transactions"]
        for row in segments
    ) == total

    assert sum(
        row["flagged_transactions"]
        for row in segments
    ) == flagged

    print("PASS: Risk segmentation")

    # TEST 10: Read-only behaviour

    after = get("/analytics/summary")

    assert before == after

    print("PASS: Read-only analytics behaviour")

    print("\nFINANCIAL EXPOSURE SUMMARY")

    for key, value in exposure.items():

        print(f"{key:35s}: {value}")

    print("\n" + "=" * 60)

    print("ALL 10 ADVANCED ANALYTICS TESTS PASSED")

    print("=" * 60)


if __name__ == "__main__":
    main()
