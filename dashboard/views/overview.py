import streamlit as st
import pandas as pd

from dashboard.components.metrics import (
    render_metrics
)

from dashboard.components.charts import (
    prediction_distribution,
    investigation_status,
    fraud_score_distribution,
    transaction_volume_chart
)


def render(client):

    st.title("Fraud Detection Overview")

    st.caption(
        "Transaction monitoring and fraud alert analytics"
    )

    if st.button("Refresh Dashboard"):
        st.rerun()

    # Fetch live data from FastAPI

    with st.spinner("Loading analytics..."):

        summary = client.analytics_summary()

        predictions = client.predictions(
            limit=100
        )

        transactions = client.transactions(
            limit=100
        )

        model_info = client.model_info()


    # KPI section

    render_metrics(summary)

    st.divider()


    # Main analytics charts

    col1, col2 = st.columns(2)

    with col1:

        if summary["total_predictions"] > 0:

            st.plotly_chart(
                prediction_distribution(summary),
                width="stretch"
            )

        else:

            st.info("No predictions available.")

    with col2:

        st.plotly_chart(
            investigation_status(summary),
            width="stretch"
        )


    st.divider()


    # Model score and transaction volume charts

    col3, col4 = st.columns(2)

    with col3:

        if predictions:

            st.plotly_chart(
                fraud_score_distribution(
                    predictions,
                    model_info["threshold"]
                ),
                width="stretch"
            )

        else:

            st.info("No fraud scores available.")

    with col4:

        if transactions:

            st.plotly_chart(
                transaction_volume_chart(
                    transactions
                ),
                width="stretch"
            )

        else:

            st.info("No transactions available.")


    st.caption(
        "Distribution and volume charts use up to "
        "100 most recent records. KPI totals cover "
        "the entire database."
    )


    # Recent prediction table

    st.divider()

    st.subheader("Recent Predictions")

    if predictions:

        df = pd.DataFrame(predictions)

        df["fraud_score_percent"] = (
            df["fraud_probability"] * 100
        ).round(4)

        df["created_at"] = pd.to_datetime(
            df["created_at"],
            utc=True
        ).dt.tz_convert("Asia/Kolkata")

        display_columns = [
            "id",
            "transaction_id",
            "fraud_score_percent",
            "prediction",
            "model_version",
            "created_at"
        ]

        display_df = df[
            display_columns
        ].head(20)

        display_df = display_df.rename(
            columns={
                "id": "Prediction ID",
                "transaction_id": "Transaction ID",
                "fraud_score_percent": "Fraud Score (%)",
                "prediction": "Classification",
                "model_version": "Model Version",
                "created_at": "Created At (IST)"
            }
        )

        st.dataframe(
            display_df,
            hide_index=True,
            width="stretch"
        )

    else:

        st.info("No recent predictions.")


    st.caption(
        "Fraud alerts are model-generated flags, "
        "not confirmed fraud cases. "
        "Scores are currently uncalibrated."
    )
