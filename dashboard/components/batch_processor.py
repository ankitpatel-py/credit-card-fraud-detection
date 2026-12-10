import pandas as pd

from dashboard.api_client import APIError


def process_batches(
    client,
    records,
    batch_size,
    progress_callback=None
):

    if not 1 <= batch_size <= 1000:

        raise ValueError(
            "Batch size must be between 1 and 1000."
        )

    total = len(records)

    if total == 0:

        raise ValueError(
            "No transactions available."
        )

    all_predictions = []

    error_message = None

    failed_batch_start = None

    for start in range(
        0,
        total,
        batch_size
    ):

        end = min(
            start + batch_size,
            total
        )

        batch = records[start:end]

        try:

            response = client.predict_batch(
                batch
            )

            predictions = response.get(
                "predictions",
                []
            )

            if len(predictions) != len(batch):

                raise APIError(
                    "Unexpected number of predictions."
                )

            if response.get(
                "total_transactions"
            ) != len(batch):

                raise APIError(
                    "Batch transaction count mismatch."
                )

            all_predictions.extend(predictions)

        except APIError as exc:

            error_message = str(exc)

            failed_batch_start = start + 1

            break

        if progress_callback:

            progress_callback(
                len(all_predictions),
                total
            )

    return {
        "predictions": all_predictions,

        "processed": len(all_predictions),

        "total": total,

        "complete": (
            len(all_predictions) == total
            and error_message is None
        ),

        "error": error_message,

        "failed_batch_start": failed_batch_start
    }


def build_results_dataframe(
    source_df,
    predictions
):

    count = len(predictions)

    if count == 0:

        return pd.DataFrame()

    results = pd.DataFrame(predictions)

    results.insert(
        0,
        "source_row",
        range(1, count + 1)
    )

    if "id" in source_df.columns:

        results.insert(
            1,
            "id",
            source_df["id"]
            .iloc[:count]
            .reset_index(drop=True)
        )

    return results
