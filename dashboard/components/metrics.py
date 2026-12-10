import streamlit as st


def render_metrics(summary):

    row1 = st.columns(4)

    row1[0].metric(
        label="Total Transactions",
        value=f"{summary['total_transactions']:,}",
        border=True
    )

    row1[1].metric(
        label="Total Predictions",
        value=f"{summary['total_predictions']:,}",
        border=True
    )

    row1[2].metric(
        label="Legitimate Predictions",
        value=f"{summary['legitimate_predictions']:,}",
        border=True
    )

    row1[3].metric(
        label="Flagged Predictions",
        value=f"{summary['fraud_predictions']:,}",
        border=True
    )


    row2 = st.columns(4)

    row2[0].metric(
        label="Fraud Alert Rate",
        value=(
            f"{summary['fraud_alert_rate_percent']:.2f}%"
        ),
        border=True
    )

    row2[1].metric(
        label="Transaction Volume",
        value=(
            f"${summary['total_transaction_amount_usd']:,.2f}"
        ),
        border=True
    )

    row2[2].metric(
        label="Average Fraud Score",
        value=(
            f"{summary['average_fraud_score'] * 100:.2f}%"
        ),
        border=True
    )

    row2[3].metric(
        label="Open Alerts",
        value=f"{summary['open_alerts']:,}",
        border=True
    )
