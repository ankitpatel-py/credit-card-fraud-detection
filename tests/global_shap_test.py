import math
import numpy as np
import requests

from src.global_explainer import (
    aggregate_contributions
)


BASE_URL = "http://127.0.0.1:8001"


def get(path, params=None):

    response = requests.get(

        BASE_URL + path,

        params=params,

        timeout=60
    )

    response.raise_for_status()

    return response.json()


def main():

    print("\nGLOBAL SHAP VERIFICATION")
    print("=" * 60)

    # TEST 1: Verify aggregation mathematics

    values = np.array([

        [-1.2, 0.4, 0.2],

        [1.5, -0.3, 0.1],

        [0.8, 0.6, -0.4],

        [-0.5, 0.2, 0.3]
    ])

    names = [
        "merchant",
        "velocity",
        "cvv"
    ]

    labels = [0, 1, 1, 0]

    aggregated = aggregate_contributions(
        values,
        names,
        labels
    )

    np.testing.assert_allclose(

        [
            item["mean_abs_shap"]
            for item in aggregated
        ],

        [1.0, 0.375, 0.25]
    )

    print("PASS: Mean absolute SHAP mathematics")

    # TEST 2: Signed mean

    assert math.isclose(

        aggregated[0]["mean_shap"],

        0.15,

        abs_tol=1e-9
    )

    print("PASS: Signed SHAP mathematics")

    # TEST 3: Class-specific importance

    assert math.isclose(

        aggregated[0]["flagged_mean_abs_shap"],

        1.15,

        abs_tol=1e-9
    )

    assert math.isclose(

        aggregated[0]["legitimate_mean_abs_shap"],

        0.85,

        abs_tol=1e-9
    )

    print("PASS: Class-specific aggregation")

    # TEST 4: Missing class

    single_class = aggregate_contributions(

        values,

        names,

        [0, 0, 0, 0]
    )

    assert all(

        item["flagged_mean_abs_shap"] is None

        for item in single_class
    )

    print("PASS: Missing class handling")

    before = get("/analytics/summary")

    # TEST 5: API sample size

    result = get(

        "/analytics/global-shap",

        params={"sample_size": 100}
    )

    n = result["sample_size"]

    assert 1 <= n <= 100

    print("PASS: Bounded sample size")

    # TEST 6: Class count consistency

    assert (

        result["flagged_count"]

        + result["legitimate_count"]

        == n
    )

    print("PASS: Sample class counts")

    # TEST 7: Feature count

    importance = result["importance"]

    assert len(importance) == 69

    assert result["feature_count"] == 69

    assert len({

        item["transformed_feature"]

        for item in importance

    }) == 69

    print("PASS: All 69 transformed features")

    # TEST 8: Mathematical reconstruction

    assert result["max_margin_error"] < 1e-5

    assert result["max_score_error"] < 1e-6

    print("PASS: Batch SHAP reconstruction")

    # TEST 9: Ranking order

    scores = [

        item["mean_abs_shap"]

        for item in importance
    ]

    assert scores == sorted(
        scores,
        reverse=True
    )

    assert all(
        np.isfinite(value) and value >= 0
        for value in scores
    )

    assert [

        item["rank"]

        for item in importance

    ] == list(range(1, 70))

    print("PASS: Feature importance ranking")

    # TEST 10: Grouped importance consistency

    for item in importance:

        flagged = (
            item["flagged_mean_abs_shap"]
            or 0
        )

        legitimate = (
            item["legitimate_mean_abs_shap"]
            or 0
        )

        expected = (

            flagged * result["flagged_count"]

            + legitimate * result["legitimate_count"]

        ) / n

        assert math.isclose(

            expected,

            item["mean_abs_shap"],

            abs_tol=1e-8
        )

    print("PASS: Weighted class importance consistency")

    # TEST 11: API validation

    for invalid in [0, 201]:

        response = requests.get(

            BASE_URL + "/analytics/global-shap",

            params={"sample_size": invalid},

            timeout=10
        )

        assert response.status_code == 422

    print("PASS: Invalid sample sizes rejected")

    # TEST 12: Read-only behaviour

    after = get("/analytics/summary")

    assert before == after

    print("PASS: Read-only global SHAP behaviour")

    print("\nGLOBAL SHAP SAMPLE SUMMARY")
    print("=" * 60)

    for key in [

        "sample_size",

        "flagged_count",

        "legitimate_count",

        "feature_count",

        "model_version",

        "max_margin_error",

        "max_score_error"

    ]:

        print(f"{key:30s}: {result[key]}")

    print("\nTOP 15 GLOBAL FEATURES")
    print("=" * 60)

    for item in importance[:15]:

        print(

            f"{item['rank']:2d}. "

            f"{item['feature']:38s}"

            f"{item['mean_abs_shap']:.6f}"
        )

    print("\nALL 12 GLOBAL SHAP TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
