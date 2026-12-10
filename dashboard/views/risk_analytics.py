from dashboard.views import global_shap
import pandas as pd
import streamlit as st

from dashboard.components.analytics_charts import (
    grouped_risk_chart,
    grouped_volume_chart,
    financial_exposure_chart,
    investigation_exposure_chart,
    temporal_heatmap,
    risk_segment_chart
)


def download_records(records, filename, key):

    df = pd.DataFrame(records)

    st.download_button(

        "Download Analytics CSV",

        data=df.to_csv(
            index=False
        ).encode("utf-8"),

        file_name=filename,

        mime="text/csv",

        key=key
    )


# ==========================================
# FINANCIAL EXPOSURE SECTION
# ==========================================

def render_financial_exposure(client):

    exposure = client.financial_exposure()

    st.subheader("Financial Exposure")

    total = exposure["total_transactions"]

    flagged = exposure["flagged_transactions"]

    legitimate = total - flagged

    amount = exposure["total_amount_usd"]

    flagged_amount = exposure["flagged_amount_usd"]

    row1 = st.columns(4)

    row1[0].metric(
        "Total Transaction Value",
        f"${amount:,.2f}",
        border=True
    )

    row1[1].metric(
        "Flagged Transaction Value",
        f"${flagged_amount:,.2f}",
        border=True
    )

    row1[2].metric(
        "Exposure Ratio",
        f"{exposure['exposure_ratio_percent']:.2f}%",
        border=True
    )

    row1[3].metric(
        "Pending Investigation Value",
        f"${exposure['pending_amount_usd']:,.2f}",
        border=True
    )

    row2 = st.columns(4)

    row2[0].metric(
        "Transactions",
        f"{total:,}",
        border=True
    )

    row2[1].metric(
        "Flagged Transactions",
        f"{flagged:,}",
        border=True
    )

    row2[2].metric(
        "Confirmed Transaction Value",
        f"${exposure['confirmed_amount_usd']:,.2f}",
        border=True
    )

    row2[3].metric(
        "Dismissed Transaction Value",
        f"${exposure['dismissed_amount_usd']:,.2f}",
        border=True
    )

    if total == 0:

        st.info("No transaction history available.")

        return

    col1, col2 = st.columns(2)

    with col1:

        st.plotly_chart(
            financial_exposure_chart(exposure),
            width="stretch"
        )

    with col2:

        st.plotly_chart(
            investigation_exposure_chart(exposure),
            width="stretch"
        )

    st.subheader("Average Transaction Value")

    col3, col4 = st.columns(2)

    average_flagged = (
        flagged_amount / flagged
        if flagged else None
    )

    average_legitimate = (
        (amount - flagged_amount) / legitimate
        if legitimate else None
    )

    col3.metric(
        "Average Flagged Amount",
        f"${average_flagged:,.2f}"
        if average_flagged is not None
        else "N/A"
    )

    col4.metric(
        "Average Unflagged Amount",
        f"${average_legitimate:,.2f}"
        if average_legitimate is not None
        else "N/A"
    )

    st.info(
        "Flagged and confirmed transaction values "
        "are not measurements of actual financial loss."
    )

    download_records(
        [exposure],
        "financial_exposure.csv",
        "download_financial_exposure"
    )


# ==========================================
# MERCHANT AND CHANNEL RISK
# ==========================================

def render_grouped_risk(client, group):

    if group == "Merchant":

        records = client.merchant_risk()

    else:

        records = client.channel_risk()

    st.subheader(f"{group} Risk Analysis")

    if not records:

        st.info("No records available.")

        return

    df = pd.DataFrame(records)

    minimum = st.number_input(

        "Minimum Transactions Per Category",

        min_value=1,

        value=1,

        step=1,

        key=f"minimum_{group}_transactions"
    )

    filtered = df[
        df["total_transactions"] >= minimum
    ].copy()

    if filtered.empty:

        st.warning(
            "No categories meet the selected "
            "minimum transaction count."
        )

        return

    highest_rate = filtered.loc[
        filtered["alert_rate_percent"].idxmax()
    ]

    highest_exposure = filtered.loc[
        filtered["flagged_amount_usd"].idxmax()
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(

        "Displayed Categories",

        len(filtered),

        border=True
    )

    col2.metric(

        "Highest Alert Rate",

        f"{highest_rate['alert_rate_percent']:.2f}%",

        border=True
    )

    col3.metric(

        "Highest Flagged Value",

        f"${highest_exposure['flagged_amount_usd']:,.2f}",

        border=True
    )

    st.caption(
        f"Highest alert rate: "
        f"{highest_rate['category']} | "
        f"Highest flagged value: "
        f"{highest_exposure['category']}"
    )

    filtered_records = filtered.to_dict(
        orient="records"
    )

    st.plotly_chart(

        grouped_risk_chart(
            filtered_records,
            group
        ),

        width="stretch"
    )

    st.plotly_chart(

        grouped_volume_chart(
            filtered_records,
            group
        ),

        width="stretch"
    )

    st.subheader("Category Statistics")

    st.dataframe(

        filtered,

        hide_index=True,

        width="stretch",

        column_config={

            "alert_rate_percent":
                st.column_config.NumberColumn(
                    "Alert Rate (%)",
                    format="%.2f%%"
                ),

            "total_amount_usd":
                st.column_config.NumberColumn(
                    "Total Amount",
                    format="$%.2f"
                ),

            "flagged_amount_usd":
                st.column_config.NumberColumn(
                    "Flagged Amount",
                    format="$%.2f"
                ),

            "average_fraud_score":
                st.column_config.NumberColumn(
                    "Average Model Score",
                    format="%.6f"
                )
        }
    )

    st.caption(
        "Small transaction counts can produce "
        "misleadingly high alert rates. "
        "These results describe only stored transactions."
    )

    download_records(

        filtered_records,

        f"{group.lower()}_risk.csv",

        f"download_{group}_risk"
    )


# ==========================================
# TEMPORAL RISK SECTION
# ==========================================

def render_temporal_risk(client):

    st.subheader("Temporal Risk Analysis")

    records = client.temporal_risk()

    if not records:

        st.info("No temporal records available.")

        return

    options = {

        "Alert Rate (%)":
            "alert_rate_percent",

        "Total Transactions":
            "total_transactions",

        "Flagged Transactions":
            "flagged_transactions"
    }

    selected = st.radio(

        "Heatmap Metric",

        options=list(options),

        horizontal=True
    )

    st.plotly_chart(

        temporal_heatmap(
            records,
            metric=options[selected]
        ),

        width="stretch"
    )

    st.caption(
        "Blank cells indicate no observed transactions. "
        "Day 0–6 preserves the dataset's original encoding."
    )

    df = pd.DataFrame(records)

    st.subheader("Hourly Transaction Statistics")

    hourly = (
        df.groupby("hour", as_index=False)[
            [
                "total_transactions",
                "flagged_transactions"
            ]
        ].sum()
    )

    hourly["alert_rate_percent"] = (
        hourly["flagged_transactions"]
        / hourly["total_transactions"] * 100
    )

    st.dataframe(

        hourly,

        hide_index=True,

        width="stretch",

        column_config={
            "alert_rate_percent":
                st.column_config.NumberColumn(
                    "Alert Rate (%)",
                    format="%.2f%%"
                )
        }
    )

    download_records(

        records,

        "temporal_risk.csv",

        "download_temporal_risk"
    )


# ==========================================
# RISK SEGMENTATION SECTION
# ==========================================

def render_risk_segments(client):

    st.subheader("Model Score Segmentation")

    records = client.risk_segments()

    if not records:

        st.info("No prediction records available.")

        return

    st.plotly_chart(

        risk_segment_chart(records),

        width="stretch"
    )

    df = pd.DataFrame(records)

    st.dataframe(

        df,

        hide_index=True,

        width="stretch"
    )

    st.caption(
        "Score bands are analytical groupings, "
        "not calibrated probabilities of fraud. "
        "Original predictions retain their deployed "
        "decision thresholds."
    )

    download_records(

        records,

        "risk_segments.csv",

        "download_risk_segments"
    )


# ==========================================
# MAIN ANALYTICS PAGE
# ==========================================

def render(client):

    st.title("Advanced Risk Analytics")

    st.caption(
        "Business intelligence and risk monitoring "
        "across stored transaction predictions."
    )

    st.warning(
        "Demonstration dataset. Observed alert rates "
        "are not real-world fraud prevalence."
    )

    if st.button("Refresh Analytics"):

        st.rerun()

    section = st.radio(

        "Analytics Section",

        options=[
            "Financial Exposure",
            "Merchant Risk",
            "Channel Risk",
            "Temporal Risk",
            "Global SHAP", "Risk Segmentation"
        ],

        horizontal=True,

        label_visibility="collapsed"
    )

    st.divider()

    if section == "Global SHAP":
        global_shap.render(client)
        return

    if section == "Financial Exposure":

        render_financial_exposure(client)

    elif section == "Merchant Risk":

        render_grouped_risk(
            client,
            "Merchant"
        )

    elif section == "Channel Risk":

        render_grouped_risk(
            client,
            "Channel"
        )

    elif section == "Temporal Risk":

        render_temporal_risk(client)

    else:

        render_risk_segments(client)
