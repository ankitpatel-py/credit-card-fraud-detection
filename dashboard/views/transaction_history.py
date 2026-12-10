import streamlit as st

from dashboard.components.pagination import (
    render_pagination
)

from dashboard.components.history_utils import (
    prepare_transactions,
    prepare_predictions,
    sort_records,
    export_csv
)

from dashboard.components.transaction_details import (
    render_transaction_details
)


# ==========================================
# TRANSACTION HISTORY TAB
# ==========================================

def render_transactions(client, summary):

    st.subheader("Stored Transactions")

    total_records = summary[
        "total_transactions"
    ]

    limit, offset = render_pagination(
        total_records,
        key="transaction_history"
    )

    records = client.transactions(
        limit=limit,
        offset=offset
    )

    df = prepare_transactions(records)

    if df.empty:

        st.info("No transactions available.")

        return

    sorting = st.selectbox(

        "Sort current page by",

        options=[
            "Newest First",
            "Oldest First",
            "Highest Amount",
            "Lowest Amount"
        ],

        key="transaction_sort"
    )

    sort_options = {
        "Newest First": ("created_at", False),

        "Oldest First": ("created_at", True),

        "Highest Amount": ("amount_usd", False),

        "Lowest Amount": ("amount_usd", True)
    }

    column, ascending = sort_options[
        sorting
    ]

    df = sort_records(
        df,
        column,
        ascending
    )

    display_columns = [
        "id",
        "amount_usd",
        "merchant_category",
        "channel",
        "created_at"
    ]

    display_df = df[
        display_columns
    ]

    st.dataframe(

        display_df,

        hide_index=True,

        width="stretch",

        column_config={

            "id": st.column_config.NumberColumn(
                "Transaction ID",
                format="%d"
            ),

            "amount_usd":
                st.column_config.NumberColumn(
                    "Amount (USD)",
                    format="$%.2f"
                ),

            "merchant_category": "Merchant",

            "channel": "Channel",

            "created_at":
                st.column_config.DatetimeColumn(
                    "Created At (IST)",
                    format="DD MMM YYYY, HH:mm:ss",
                    timezone="Asia/Kolkata"
                )
        }
    )

    st.caption(
        "Sorting and export apply only "
        "to the current page."
    )

    st.download_button(

        "Download Transaction Page",

        data=export_csv(df),

        file_name="transaction_history.csv",

        mime="text/csv",

        key="download_transaction_history"
    )


# ==========================================
# PREDICTION HISTORY TAB
# ==========================================

def render_predictions(client, summary):

    st.subheader("Prediction History")

    classification = st.radio(

        "Classification",

        options=[
            "All",
            "Legitimate",
            "Fraud Alert"
        ],

        horizontal=True,

        key="history_classification"
    )

    if classification == "All":

        is_fraud = None

        total_records = summary[
            "total_predictions"
        ]

    elif classification == "Legitimate":

        is_fraud = 0

        total_records = summary[
            "legitimate_predictions"
        ]

    else:

        is_fraud = 1

        total_records = summary[
            "fraud_predictions"
        ]

    limit, offset = render_pagination(

        total_records,

        key=f"prediction_history_{classification}"
    )

    records = client.predictions(

        limit=limit,

        offset=offset,

        is_fraud=is_fraud
    )

    df = prepare_predictions(records)

    if df.empty:

        st.info(
            "No predictions match this filter."
        )

        return

    sorting = st.selectbox(

        "Sort current page by",

        options=[
            "Newest First",
            "Oldest First",
            "Highest Fraud Score",
            "Lowest Fraud Score"
        ],

        key="prediction_history_sort"
    )

    sort_options = {

        "Newest First": (
            "created_at",
            False
        ),

        "Oldest First": (
            "created_at",
            True
        ),

        "Highest Fraud Score": (
            "fraud_probability",
            False
        ),

        "Lowest Fraud Score": (
            "fraud_probability",
            True
        )
    }

    column, ascending = sort_options[
        sorting
    ]

    df = sort_records(
        df,
        column,
        ascending
    )

    display_columns = [

        "id",

        "transaction_id",

        "fraud_score_percent",

        "threshold_percent",

        "prediction",

        "model_version",

        "created_at"
    ]

    st.dataframe(

        df[display_columns],

        hide_index=True,

        width="stretch",

        column_config={

            "id": "Prediction ID",

            "transaction_id": "Transaction ID",

            "fraud_score_percent":
                st.column_config.ProgressColumn(
                    "Fraud Score (%)",

                    min_value=0,

                    max_value=100,

                    format="%.4f%%"
                ),

            "threshold_percent":
                st.column_config.NumberColumn(
                    "Threshold (%)",

                    format="%.4f%%"
                ),

            "prediction": "Classification",

            "model_version": "Model Version",

            "created_at":
                st.column_config.DatetimeColumn(
                    "Created At (IST)",

                    format="DD MMM YYYY, HH:mm:ss",

                    timezone="Asia/Kolkata"
                )
        }
    )

    # Current page statistics

    flagged = int(
        df["is_fraud"].sum()
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Displayed Predictions",
        len(df)
    )

    col2.metric(
        "Displayed Fraud Alerts",
        flagged
    )

    col3.metric(
        "Average Displayed Score",
        f"{df['fraud_probability'].mean() * 100:.4f}%"
    )

    st.caption(
        "These statistics, sorting and CSV export "
        "apply to the current page only."
    )

    st.download_button(

        "Download Prediction Page",

        data=export_csv(df),

        file_name="prediction_history.csv",

        mime="text/csv",

        key="download_prediction_history"
    )

    # Select a prediction for inspection

    st.divider()

    st.subheader("Inspect Prediction")

    selected_id = st.selectbox(

        "Select Prediction ID",

        options=df["id"].tolist(),

        key="inspect_prediction_id"
    )

    selected = df.loc[
        df["id"] == selected_id
    ].iloc[0]

    col4, col5 = st.columns(2)

    col4.metric(

        "Fraud Score",

        f"{selected['fraud_score_percent']:.4f}%"
    )

    col5.metric(

        "Decision Threshold",

        f"{selected['threshold_percent']:.4f}%"
    )

    if selected["is_fraud"] == 1:

        st.error("Fraud Alert")

    else:

        st.success("Legitimate")

    st.write(
        "**Transaction ID:**",
        int(selected["transaction_id"])
    )

    st.write(
        "**Model:**",
        selected["model_name"]
    )

    st.write(
        "**Model Version:**",
        selected["model_version"]
    )

    if st.button(
        "View Associated Transaction"
    ):

        transaction = client.transaction_detail(
            int(selected["transaction_id"])
        )

        st.json(transaction)


# ==========================================
# MAIN HISTORY PAGE
# ==========================================

def render(client):

    st.title("Transaction History")

    st.caption(
        "Explore historical transactions and "
        "machine learning predictions."
    )

    if st.button("Refresh History"):

        st.rerun()

    summary = client.analytics_summary()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(

        "Total Transactions",

        f"{summary['total_transactions']:,}",

        border=True
    )

    col2.metric(

        "Total Predictions",

        f"{summary['total_predictions']:,}",

        border=True
    )

    col3.metric(

        "Legitimate",

        f"{summary['legitimate_predictions']:,}",

        border=True
    )

    col4.metric(

        "Fraud Alerts",

        f"{summary['fraud_predictions']:,}",

        border=True
    )

    st.divider()

    section = st.radio(

        "History Section",

        options=[
            "Transactions",
            "Predictions",
            "Transaction Lookup"
        ],

        horizontal=True,

        label_visibility="collapsed",

        key="history_section"
    )

    if section == "Transactions":

        render_transactions(
            client,
            summary
        )

    elif section == "Predictions":

        render_predictions(
            client,
            summary
        )

    else:

        render_transaction_details(
            client,
            key="transaction_history"
        )

    st.caption(
        "Read-only interface. Viewing records "
        "does not generate new predictions."
    )
