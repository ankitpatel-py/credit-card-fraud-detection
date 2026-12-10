import streamlit as st
import plotly.express as px

from dashboard.config import COLORS


def render_batch_results(
    df,
    total_uploaded
):

    if df.empty:

        st.info(
            "No acknowledged predictions available."
        )

        return

    total = len(df)

    flagged = int(
        df["is_fraud"].sum()
    )

    legitimate = total - flagged

    alert_rate = (
        flagged / total * 100
    )

    st.subheader("Batch Prediction Results")

    st.caption(
        f"Showing {total:,} acknowledged predictions "
        f"from {total_uploaded:,} uploaded transactions."
    )

    # Metrics

    cols = st.columns(4)

    cols[0].metric(
        "Processed",
        f"{total:,}",
        border=True
    )

    cols[1].metric(
        "Legitimate",
        f"{legitimate:,}",
        border=True
    )

    cols[2].metric(
        "Flagged",
        f"{flagged:,}",
        border=True
    )

    cols[3].metric(
        "Alert Rate",
        f"{alert_rate:.2f}%",
        border=True
    )

    # Charts

    chart_df = df.copy()

    chart_df["fraud_score_percent"] = (
        chart_df["fraud_probability"] * 100
    )

    col1, col2 = st.columns(2)

    with col1:

        distribution = px.pie(
            names=[
                "Legitimate",
                "Fraud Alert"
            ],

            values=[
                legitimate,
                flagged
            ],

            hole=0.6,

            title="Prediction Distribution",

            color=[
                "Legitimate",
                "Fraud Alert"
            ],

            color_discrete_map={
                "Legitimate": COLORS["legitimate"],
                "Fraud Alert": COLORS["fraud"]
            }
        )

        st.plotly_chart(
            distribution,
            width="stretch"
        )

    with col2:

        histogram = px.histogram(
            chart_df,

            x="fraud_score_percent",

            color="prediction",

            nbins=30,

            title="Fraud Score Distribution",

            color_discrete_map={
                "Legitimate": COLORS["legitimate"],
                "Fraud Alert": COLORS["fraud"]
            }
        )

        thresholds = df[
            "threshold"
        ].unique()

        if len(thresholds) == 1:

            histogram.add_vline(
                x=float(thresholds[0]) * 100,

                line_dash="dash",

                line_color=COLORS["warning"],

                annotation_text="Threshold"
            )

        histogram.update_layout(
            xaxis_title="Fraud Score (%)",
            yaxis_title="Transactions"
        )

        st.plotly_chart(
            histogram,
            width="stretch"
        )

    st.divider()

    # Filter prediction results

    st.subheader("Prediction Records")

    selection = st.radio(
        "Filter results",

        [
            "All",
            "Legitimate",
            "Fraud Alert"
        ],

        horizontal=True,

        key="batch_result_filter"
    )

    display_df = df.copy()

    if selection != "All":

        display_df = display_df[
            display_df["prediction"] == selection
        ]

    display_df = display_df.sort_values(
        "fraud_probability",
        ascending=False
    )

    st.dataframe(
        display_df,
        hide_index=True,
        width="stretch"
    )

    st.caption(
        f"Showing {len(display_df):,} "
        f"of {total:,} predictions."
    )

    # Download results

    st.download_button(
        label="Download All Predictions",

        data=df.to_csv(index=False).encode(
            "utf-8"
        ),

        file_name="batch_predictions.csv",

        mime="text/csv",

        type="primary",

        key="download_all_batch_results"
    )

    fraud_only = df[
        df["is_fraud"] == 1
    ]

    if not fraud_only.empty:

        st.download_button(
            label="Download Flagged Transactions",

            data=fraud_only.to_csv(
                index=False
            ).encode("utf-8"),

            file_name="flagged_transactions.csv",

            mime="text/csv",

            key="download_flagged_batch_results"
        )

    st.caption(
        "Fraud scores are uncalibrated model scores. "
        "Flagged transactions require investigation."
    )
