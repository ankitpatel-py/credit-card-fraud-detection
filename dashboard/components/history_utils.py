import pandas as pd


def prepare_transactions(records):

    df = pd.DataFrame(records)

    if df.empty:

        return df

    df["amount_usd"] = pd.to_numeric(
        df["amount_usd"]
    )

    df["created_at"] = (
        pd.to_datetime(
            df["created_at"],
            utc=True
        )
        .dt.tz_convert("Asia/Kolkata")
    )

    return df


def prepare_predictions(records):

    df = pd.DataFrame(records)

    if df.empty:

        return df

    df["fraud_score_percent"] = (
        df["fraud_probability"] * 100
    )

    df["threshold_percent"] = (
        df["threshold"] * 100
    )

    df["created_at"] = (
        pd.to_datetime(
            df["created_at"],
            utc=True
        )
        .dt.tz_convert("Asia/Kolkata")
    )

    return df


def sort_records(df, column, ascending=False):

    if df.empty:

        return df

    if column not in df.columns:

        raise ValueError(
            f"Unknown sorting column: {column}"
        )

    return df.sort_values(
        by=column,
        ascending=ascending,
        kind="stable"
    ).reset_index(drop=True)


def export_csv(df):

    return df.to_csv(
        index=False
    ).encode("utf-8")
