import pandas as pd

from src.config import (
    INPUT_FEATURES,
    BINARY_FEATURES
)


CATEGORICAL_FEATURES = [

    "merchant_category",

    "card_type",

    "auth_method",

    "channel",

    "device_type"
]


INTEGER_FEATURES = [

    "txn_count_last_24h",

    "card_age_months",

    "customer_age",

    "cvv_retry_count",

    "time_of_day_hour",

    "day_of_week",

    "prior_disputes",

    *BINARY_FEATURES
]


def prepare_model_inputs(df):

    missing = set(INPUT_FEATURES) - set(df.columns)

    if missing:

        raise ValueError(
            f"Missing input features: {sorted(missing)}"
        )

    result = df[list(INPUT_FEATURES)].copy()

    if result.empty or result.isna().any().any():

        raise ValueError(
            "Empty or incomplete transaction data"
        )

    for feature in INPUT_FEATURES:

        if feature in CATEGORICAL_FEATURES:

            result[feature] = result[
                feature
            ].astype(str)

        elif feature in INTEGER_FEATURES:

            values = pd.to_numeric(
                result[feature],
                errors="raise"
            )

            if not (values % 1 == 0).all():

                raise ValueError(
                    f"Non-integer values in {feature}"
                )

            result[feature] = values.astype("int64")

        else:

            result[feature] = pd.to_numeric(

                result[feature],

                errors="raise"

            ).astype("float64")

    for feature in BINARY_FEATURES:

        if not result[feature].isin([0, 1]).all():

            raise ValueError(
                f"Invalid binary values: {feature}"
            )

    return result.reset_index(drop=True)
