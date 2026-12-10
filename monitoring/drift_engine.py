import numpy as np
import pandas as pd

from scipy.stats import ks_2samp

from monitoring.config import (
    DEFAULT_BINS,
    SMOOTHING_EPSILON,
    PSI_WARNING_THRESHOLD,
    PSI_DRIFT_THRESHOLD,
    MIN_CURRENT_SAMPLE_SIZE,
    MONITORED_FEATURES,
    DISCRETE_FEATURES
)


def drift_status(psi):

    if psi < PSI_WARNING_THRESHOLD:

        return "STABLE"

    if psi < PSI_DRIFT_THRESHOLD:

        return "MODERATE"

    return "SIGNIFICANT"


def calculate_psi(
    reference_counts,
    current_counts
):

    reference_counts = np.asarray(
        reference_counts,
        dtype=float
    )

    current_counts = np.asarray(
        current_counts,
        dtype=float
    )

    if reference_counts.shape != current_counts.shape:

        raise ValueError("Distribution shape mismatch")

    if reference_counts.sum() <= 0:

        raise ValueError("Empty reference distribution")

    if current_counts.sum() <= 0:

        raise ValueError("Empty current distribution")

    p = (
        reference_counts
        / reference_counts.sum()
    )

    q = (
        current_counts
        / current_counts.sum()
    )

    # Prevent log(0) and division by zero

    p = np.maximum(
        p,
        SMOOTHING_EPSILON
    )

    q = np.maximum(
        q,
        SMOOTHING_EPSILON
    )

    # Renormalize after smoothing

    p = p / p.sum()

    q = q / q.sum()

    contributions = (

        (q - p)

        * np.log(q / p)
    )

    return float(contributions.sum())


def numeric_drift(
    reference,
    current,
    bins=DEFAULT_BINS
):

    reference = pd.to_numeric(
        pd.Series(reference),
        errors="coerce"
    ).to_numpy(dtype=float)

    current = pd.to_numeric(
        pd.Series(current),
        errors="coerce"
    ).to_numpy(dtype=float)

    reference_valid = reference[
        np.isfinite(reference)
    ]

    current_valid = current[
        np.isfinite(current)
    ]

    reference_missing = (
        len(reference)
        - len(reference_valid)
    )

    current_missing = (
        len(current)
        - len(current_valid)
    )

    if len(reference_valid) == 0:

        raise ValueError("No valid reference values")

    # Derive boundaries from reference data only

    quantiles = np.linspace(
        0,
        1,
        bins + 1
    )

    boundaries = np.unique(
        np.quantile(
            reference_valid,
            quantiles
        )
    )

    if len(boundaries) == 1:

        # Preserve exact constant values separately
        # from smaller and larger observations.

        value = boundaries[0]

        edges = np.array([

            -np.inf,

            value,

            np.nextafter(value, np.inf),

            np.inf
        ])

    else:

        edges = np.unique(

            np.concatenate([

                [-np.inf],

                boundaries,

                [np.inf]
            ])
        )

    reference_counts = np.histogram(

        reference_valid,

        bins=edges

    )[0]

    current_counts = np.histogram(

        current_valid,

        bins=edges

    )[0]

    # Include missing values as a separate bin

    reference_counts = np.append(
        reference_counts,
        reference_missing
    )

    current_counts = np.append(
        current_counts,
        current_missing
    )

    psi = calculate_psi(

        reference_counts,

        current_counts
    )

    ks = None

    if len(current_valid) > 0:

        ks = float(

            ks_2samp(

                reference_valid,

                current_valid

            ).statistic
        )

    labels = []

    for left, right in zip(
        edges[:-1],
        edges[1:]
    ):

        labels.append(

            f"[{left:.8g}, {right:.8g})"
        )

    labels.append("Missing / invalid")

    return {

        "psi": psi,

        "ks_statistic": ks,

        "status": drift_status(psi),

        "reference_mean": float(
            reference_valid.mean()
        ),

        "current_mean": (

            float(current_valid.mean())

            if len(current_valid)

            else None
        ),

        "reference_missing_percent": (

            reference_missing

            / len(reference)

            * 100
        ),

        "current_missing_percent": (

            current_missing

            / len(current)

            * 100
        ),

        "distribution": {

            "labels": labels,

            "reference_percent": (

                reference_counts

                / len(reference)

                * 100

            ).tolist(),

            "current_percent": (

                current_counts

                / len(current)

                * 100

            ).tolist()
        }
    }


def categorical_drift(
    reference,
    current
):

    reference = pd.Series(reference).astype(
        "string"
    )

    current = pd.Series(current).astype(
        "string"
    )

    reference_counts = (

        reference.dropna()

        .value_counts()
    )

    current_counts = (

        current.dropna()

        .value_counts()
    )

    categories = sorted(

        set(reference_counts.index)

        | set(current_counts.index)
    )

    ref = reference_counts.reindex(

        categories,

        fill_value=0

    ).to_numpy()

    cur = current_counts.reindex(

        categories,

        fill_value=0

    ).to_numpy()

    reference_missing = int(
        reference.isna().sum()
    )

    current_missing = int(
        current.isna().sum()
    )

    ref = np.append(
        ref,
        reference_missing
    )

    cur = np.append(
        cur,
        current_missing
    )

    psi = calculate_psi(
        ref,
        cur
    )

    unseen = sorted(

        set(current_counts.index)

        - set(reference_counts.index)
    )

    return {

        "psi": psi,

        "ks_statistic": None,

        "status": drift_status(psi),

        "unseen_categories": unseen,

        "reference_missing_percent": (

            reference_missing

            / len(reference)

            * 100
        ),

        "current_missing_percent": (

            current_missing

            / len(current)

            * 100
        ),

        "distribution": {

            "labels": [

                *categories,

                "Missing / invalid"
            ],

            "reference_percent": (

                ref / len(reference) * 100

            ).tolist(),

            "current_percent": (

                cur / len(current) * 100

            ).tolist()
        }
    }


def detect_drift(
    reference,
    current
):

    if reference.empty:

        raise ValueError("Reference dataset is empty")

    if current.empty:

        raise ValueError("Current dataset is empty")

    results = []

    for feature in MONITORED_FEATURES:

        if feature not in reference.columns:

            raise ValueError(
                f"Missing reference feature: {feature}"
            )

        if feature not in current.columns:

            raise ValueError(
                f"Missing current feature: {feature}"
            )

        if feature in DISCRETE_FEATURES:

            result = categorical_drift(

                reference[feature],

                current[feature]
            )

            result["feature_type"] = "categorical"

        else:

            result = numeric_drift(

                reference[feature],

                current[feature]
            )

            result["feature_type"] = "numerical"

        result["feature"] = feature

        results.append(result)

    results.sort(

        key=lambda item: item["psi"],

        reverse=True
    )

    counts = {

        "STABLE": 0,

        "MODERATE": 0,

        "SIGNIFICANT": 0
    }

    for result in results:

        counts[result["status"]] += 1

    return {

        "reference_size": len(reference),

        "current_size": len(current),

        "feature_count": len(results),

        "stable_count": counts["STABLE"],

        "moderate_count": counts["MODERATE"],

        "significant_count": counts["SIGNIFICANT"],

        "sufficient_sample": (

            len(current)

            >= MIN_CURRENT_SAMPLE_SIZE
        ),

        "features": results
    }
