import hashlib

import pandas as pd
import streamlit as st

from dashboard.config import (
    MAX_UPLOAD_ROWS,
    MAX_UPLOAD_MB,
    DEFAULT_BATCH_SIZE,
    MAX_BATCH_SIZE
)

from dashboard.components.csv_validator import (
    load_csv,
    validate_dataset,
    CSVValidationError
)

from dashboard.components.batch_processor import (
    process_batches,
    build_results_dataframe
)

from dashboard.components.batch_results import (
    render_batch_results
)

from src.config import INPUT_FEATURES


def render(client):

    st.title("Batch Transaction Prediction")

    st.caption(
        "Upload a CSV file to analyze multiple "
        "transactions using the fraud detection model."
    )

    st.info(
        f"Maximum {MAX_UPLOAD_ROWS:,} rows "
        f"and {MAX_UPLOAD_MB} MB per file. "
        "Successful batches are stored in PostgreSQL. "
        "Use demonstration data only."
    )

    # Downloadable empty CSV template

    template = pd.DataFrame(
        columns=["id"] + list(INPUT_FEATURES)
    )

    st.download_button(
        "Download CSV Template",

        data=template.to_csv(
            index=False
        ).encode("utf-8"),

        file_name="transaction_template.csv",

        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload Transaction Dataset",

        type=["csv"],

        accept_multiple_files=False
    )

    if uploaded_file is None:

        st.info(
            "Upload a CSV file to continue."
        )

        return

    # Identify the uploaded file

    file_hash = hashlib.sha256(
        uploaded_file.getvalue()
    ).hexdigest()

    previous_hash = st.session_state.get(
        "batch_file_hash"
    )

    if previous_hash != file_hash:

        st.session_state.pop(
            "batch_run",
            None
        )

        st.session_state[
            "batch_file_hash"
        ] = file_hash

    # Read and validate CSV

    try:

        df = load_csv(uploaded_file)

        validation = validate_dataset(df)

    except CSVValidationError as exc:

        st.error(str(exc))

        return

    st.subheader("Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Transactions",
        f"{len(df):,}"
    )

    col2.metric(
        "Uploaded Columns",
        len(df.columns)
    )

    col3.metric(
        "Required Features",
        len(INPUT_FEATURES)
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        hide_index=True,
        width="stretch"
    )

    if validation["extra_columns"]:

        st.warning(
            "The following extra columns will "
            "not be sent to the model: "
            + ", ".join(
                validation["extra_columns"]
            )
        )

    if not validation["valid"]:

        st.error(
            f"{validation['invalid_rows']:,} "
            "invalid rows detected. "
            "Correct the CSV before processing."
        )

        st.dataframe(
            pd.DataFrame(
                validation["errors"]
            ),

            hide_index=True,

            width="stretch"
        )

        st.caption(
            "Showing up to 20 validation errors."
        )

        return

    st.success(
        "All transactions passed validation."
    )

    # Batch configuration

    st.subheader("Processing Configuration")

    batch_size = st.selectbox(
        "Transactions Per API Request",

        options=[
            100,
            250,
            DEFAULT_BATCH_SIZE,
            MAX_BATCH_SIZE
        ],

        index=2
    )

    batch_count = (
        len(df) + batch_size - 1
    ) // batch_size

    st.write(
        f"Required API requests: **{batch_count}**"
    )

    existing_run = st.session_state.get(
        "batch_run"
    )

    if existing_run is not None:

        st.warning(
            "This file has already been submitted "
            "during the current session. "
            "Reprocessing may create duplicate records."
        )

    allow_repeat = False

    if existing_run is not None:

        allow_repeat = st.checkbox(
            "I understand that reprocessing "
            "may create duplicate records."
        )

    start = st.button(
        "Start Batch Prediction",

        type="primary",

        disabled=(
            existing_run is not None
            and not allow_repeat
        )
    )

    if start:

        progress = st.progress(
            0.0,

            text="Starting batch prediction..."
        )

        def update_progress(
            processed,
            total
        ):

            progress.progress(

                processed / total,

                text=(
                    f"Processed {processed:,} "
                    f"of {total:,} transactions"
                )
            )

        # Prevent accidental resubmission on rerun

        st.session_state["batch_run"] = {
            "status": "started",
            "result": None
        }

        result = process_batches(

            client=client,

            records=validation["records"],

            batch_size=batch_size,

            progress_callback=update_progress
        )

        results_df = build_results_dataframe(
            df,
            result["predictions"]
        )

        st.session_state["batch_run"] = {
            "status": "finished",
            "result": result,
            "dataframe": results_df
        }

    # Display retained results

    run = st.session_state.get(
        "batch_run"
    )

    if run is None:

        return

    if run["status"] == "started":

        st.warning(
            "The previous processing attempt "
            "did not return a final result. "
            "Check transaction history before retrying."
        )

        return

    result = run["result"]

    if result["complete"]:

        st.success(
            f"Successfully processed "
            f"{result['processed']:,} transactions."
        )

    else:

        st.error(
            f"Processing stopped after "
            f"{result['processed']:,} "
            "acknowledged predictions."
        )

        st.warning(
            f"Failed batch starts at data row "
            f"{result['failed_batch_start']}."
        )

        st.write(
            "Error:", result["error"]
        )

        st.warning(
            "The failed request may already have "
            "committed database records. "
            "Check transaction history before retrying."
        )

    render_batch_results(
        run["dataframe"],
        result["total"]
    )
