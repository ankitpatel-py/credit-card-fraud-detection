import copy
import numpy as np

from dashboard.api_client import FraudAPIClient

from dashboard.components.global_shap_charts import (
    global_importance_chart,
    class_comparison_chart,
    signed_influence_chart
)


def main():

    print("\nGLOBAL SHAP DASHBOARD TESTS")
    print("=" * 60)

    client = FraudAPIClient()

    before = client.analytics_summary()

    result = client.global_shap(
        sample_size=100
    )

    assert result["feature_count"] == 69

    print("PASS: Global SHAP API integration")

    # TEST 2: Overall importance

    fig = global_importance_chart(
        result,
        top_n=15
    )

    assert len(fig.data[0].x) == 15

    print("PASS: Overall importance chart")

    # TEST 3: Correct feature ranking

    expected = sorted([

        item["mean_abs_shap"]

        for item in result["importance"]

    ], reverse=True)[:15]

    actual = sorted(

        list(fig.data[0].x),

        reverse=True
    )

    np.testing.assert_allclose(
        actual,
        expected
    )

    print("PASS: Global importance ranking")

    # TEST 4: Flagged importance

    if result["flagged_count"] > 0:

        fig = global_importance_chart(

            result,

            top_n=10,

            group="Flagged"
        )

        assert len(fig.data[0].x) == 10

        print("PASS: Flagged importance chart")

    else:

        print("SKIP: No flagged predictions")

    # TEST 5: Unflagged importance

    if result["legitimate_count"] > 0:

        fig = global_importance_chart(

            result,

            top_n=10,

            group="Unflagged"
        )

        assert len(fig.data[0].x) == 10

        print("PASS: Unflagged importance chart")

    else:

        print("SKIP: No unflagged predictions")

    # TEST 6: Class comparison

    if (

        result["flagged_count"] > 0

        and result["legitimate_count"] > 0
    ):

        fig = class_comparison_chart(
            result,
            top_n=10
        )

        assert len(fig.data) == 2

        assert len(fig.data[0].x) == 10

        assert len(fig.data[1].x) == 10

        print("PASS: Class comparison chart")

    else:

        print("SKIP: Both classes required")

    # TEST 7: Signed influence

    fig = signed_influence_chart(
        result,
        top_n=15
    )

    values = [

        float(value)

        for trace in fig.data

        for value in trace.x
    ]

    assert len(values) == 15

    assert np.isfinite(values).all()

    print("PASS: Signed influence chart")

    # TEST 8: Missing-class handling

    single_class = copy.deepcopy(result)

    single_class["flagged_count"] = 0

    single_class["legitimate_count"] = (
        result["sample_size"]
    )

    for item in single_class["importance"]:

        item["flagged_mean_abs_shap"] = None

    try:

        class_comparison_chart(single_class)

    except ValueError:

        print("PASS: Missing-class comparison handled")

    else:

        raise AssertionError(
            "Expected missing-class validation"
        )

    # TEST 9: Feature slider behaviour

    for top_n in [5, 15, 30, 69]:

        fig = global_importance_chart(
            result,
            top_n=top_n
        )

        assert len(fig.data[0].x) == top_n

    print("PASS: Top-feature selection")

    # TEST 10: Database integrity

    after = client.analytics_summary()

    assert before == after

    print("PASS: Read-only dashboard behaviour")

    print("\nACTUAL GLOBAL FEATURE IMPORTANCE")
    print("=" * 60)

    print("Sample size:", result["sample_size"])
    print("Flagged:", result["flagged_count"])
    print("Unflagged:", result["legitimate_count"])

    print()

    for item in result["importance"][:15]:

        print(

            f"{item['rank']:2d}. "

            f"{item['feature']:38s}"

            f"{item['mean_abs_shap']:.6f}"
        )

    print("\n" + "=" * 60)

    print("GLOBAL SHAP DASHBOARD TESTS COMPLETED")

    print("=" * 60)


if __name__ == "__main__":
    main()
