import numpy as np
import pandas as pd

from src.config import (
    INPUT_FEATURES,
    BINARY_FEATURES
)


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate the engineered features required
    by the trained fraud detection model.
    """

    df = df.copy()

    # Check required input features
    missing_features = [
        col for col in INPUT_FEATURES
        if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    # Preserve only required raw inputs
    df = df[INPUT_FEATURES].copy()

    if df.empty:
        raise ValueError("No transactions supplied.")

    if df.isna().any().any():
        raise ValueError(
            "Transaction data contains missing values."
        )

    # Validate binary indicators
    for col in BINARY_FEATURES:

        if not df[col].isin([0, 1]).all():
            raise ValueError(
                f"{col} must contain 0 or 1."
            )

        df[col] = df[col].astype(int)

    # 1. Amount-to-balance ratio
    df["amount_balance_ratio"] = (
        df["amount_usd"] /
        df["account_balance_usd"].replace(0, np.nan)
    )

    # 2. Transaction velocity
    df["transaction_velocity"] = (
        df["txn_count_last_24h"] /
        (df["hours_since_last_txn"] + 1)
    )

    # 3. Security risk count
    df["security_risk_count"] = (
        df["is_foreign_transaction"] +
        df["used_vpn"] +
        df["ip_country_mismatch"] +
        df["billing_shipping_mismatch"]
    )

    # 4. Cyclical hour encoding
    df["hour_sin"] = np.sin(
        2 * np.pi * df["time_of_day_hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["time_of_day_hour"] / 24
    )

    # 5. Cyclical weekday encoding
    df["day_sin"] = np.sin(
        2 * np.pi * df["day_of_week"] / 7
    )

    df["day_cos"] = np.cos(
        2 * np.pi * df["day_of_week"] / 7
    )

    # 6. Amount and merchant risk
    df["amount_merchant_risk"] = (
        df["amount_usd"] *
        df["merchant_risk_score"]
    )

    # 7. Geographic risk
    df["geographic_risk_score"] = (
        df["distance_from_home_km"] *
        (
            1 +
            df["is_foreign_transaction"] +
            df["ip_country_mismatch"]
        )
    )

    # 8. High CVV retry indicator
    df["high_cvv_retry"] = (
        df["cvv_retry_count"] >= 3
    ).astype(int)

    # Reject invalid numerical outputs
    numeric_data = df.select_dtypes(
        include=["number", "bool"]
    )

    if not np.isfinite(
        numeric_data.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Feature engineering generated invalid values."
        )

    return df