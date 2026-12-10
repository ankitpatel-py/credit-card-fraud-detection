import numpy as np
import pandas as pd

import plotly.express as px
import plotly.graph_objects as go


# ==========================================
# MERCHANT AND CHANNEL RISK
# ==========================================

def grouped_risk_chart(records, group_name):

    df = pd.DataFrame(records)

    df = df.sort_values(
        "alert_rate_percent",
        ascending=True
    )

    fig = px.bar(
        df,

        x="alert_rate_percent",

        y="category",

        orientation="h",

        color="alert_rate_percent",

        color_continuous_scale="Reds",

        range_color=[0, 100],

        hover_data=[
            "total_transactions",
            "flagged_transactions",
            "total_amount_usd",
            "flagged_amount_usd"
        ],

        text_auto=".1f",

        title=f"{group_name} Alert Rates"
    )

    fig.update_layout(

        height=max(400, len(df) * 40),

        xaxis_title="Alert Rate (%)",

        yaxis_title=None,

        coloraxis_showscale=False
    )

    fig.update_xaxes(
        range=[0, 110]
    )

    return fig


# ==========================================
# TRANSACTION VOLUME
# ==========================================

def grouped_volume_chart(records, group_name):

    df = pd.DataFrame(records)

    df["legitimate_transactions"] = (
        df["total_transactions"]
        - df["flagged_transactions"]
    )

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name="Legitimate",

            x=df["category"],

            y=df["legitimate_transactions"],

            marker_color="#16A34A"
        )
    )

    fig.add_trace(
        go.Bar(
            name="Fraud Alert",

            x=df["category"],

            y=df["flagged_transactions"],

            marker_color="#DC2626"
        )
    )

    fig.update_layout(

        barmode="stack",

        title=f"{group_name} Transaction Distribution",

        xaxis_title=None,

        yaxis_title="Transactions",

        height=450
    )

    return fig


# ==========================================
# FINANCIAL EXPOSURE
# ==========================================

def financial_exposure_chart(exposure):

    flagged = exposure["flagged_amount_usd"]

    legitimate = (
        exposure["total_amount_usd"]
        - flagged
    )

    fig = go.Figure(
        go.Pie(

            labels=[
                "Unflagged Amount",
                "Flagged Amount"
            ],

            values=[
                legitimate,
                flagged
            ],

            hole=0.6,

            marker_colors=[
                "#16A34A",
                "#DC2626"
            ],

            textinfo="percent",

            hovertemplate=(
                "%{label}<br>"
                "$%{value:,.2f}<br>"
                "%{percent}<extra></extra>"
            )
        )
    )

    fig.update_layout(

        title="Financial Exposure Distribution",

        height=420,

        legend=dict(
            orientation="h",
            y=-0.1
        )
    )

    return fig


def investigation_exposure_chart(exposure):

    df = pd.DataFrame({

        "status": [
            "Pending",
            "Confirmed",
            "Dismissed"
        ],

        "amount": [
            exposure["pending_amount_usd"],
            exposure["confirmed_amount_usd"],
            exposure["dismissed_amount_usd"]
        ]
    })

    fig = px.bar(

        df,

        x="status",

        y="amount",

        color="status",

        color_discrete_map={
            "Pending": "#F59E0B",
            "Confirmed": "#DC2626",
            "Dismissed": "#64748B"
        },

        title="Investigation Exposure",

        text_auto=".2f"
    )

    fig.update_layout(

        showlegend=False,

        xaxis_title=None,

        yaxis_title="Transaction Value (USD)",

        height=420
    )

    fig.update_yaxes(
        tickprefix="$"
    )

    return fig


# ==========================================
# TEMPORAL RISK HEATMAP
# ==========================================

def temporal_heatmap(
    records,
    metric="alert_rate_percent"
):

    df = pd.DataFrame(records)

    allowed_metrics = {
        "alert_rate_percent": "Alert Rate (%)",
        "total_transactions": "Transaction Count",
        "flagged_transactions": "Flagged Count"
    }

    if metric not in allowed_metrics:

        raise ValueError("Invalid heatmap metric")

    matrix = df.pivot(

        index="day_of_week",

        columns="hour",

        values=metric
    )

    matrix = matrix.reindex(

        index=range(7),

        columns=range(24)
    )

    counts = df.pivot(

        index="day_of_week",

        columns="hour",

        values="total_transactions"
    ).reindex(

        index=range(7),

        columns=range(24)
    )

    zmax = (
        100
        if metric == "alert_rate_percent"
        else None
    )

    fig = go.Figure(
        go.Heatmap(

            z=matrix.to_numpy(dtype=float),

            x=list(range(24)),

            y=[
                f"Day {day}"
                for day in range(7)
            ],

            customdata=counts.to_numpy(dtype=float),

            colorscale="Reds",

            zmin=0,

            zmax=zmax,

            hoverongaps=False,

            colorbar=dict(
                title=allowed_metrics[metric]
            ),

            hovertemplate=(
                "%{y}<br>"
                "Hour: %{x}:00<br>"
                + allowed_metrics[metric]
                + ": %{z:.2f}<br>"
                "Total transactions: %{customdata}"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(

        title="Temporal Transaction Risk",

        xaxis_title="Transaction Hour",

        yaxis_title="Encoded Weekday",

        height=440
    )

    fig.update_xaxes(dtick=1)

    fig.update_yaxes(autorange="reversed")

    return fig


# ==========================================
# MODEL SCORE SEGMENTATION
# ==========================================

def risk_segment_chart(records):

    df = pd.DataFrame(records)

    df = df.sort_values("band")

    df["legitimate_transactions"] = (
        df["total_transactions"]
        - df["flagged_transactions"]
    )

    fig = go.Figure()

    fig.add_trace(
        go.Bar(

            name="Legitimate",

            x=df["score_band"],

            y=df["legitimate_transactions"],

            marker_color="#16A34A"
        )
    )

    fig.add_trace(
        go.Bar(

            name="Fraud Alert",

            x=df["score_band"],

            y=df["flagged_transactions"],

            marker_color="#DC2626"
        )
    )

    fig.update_layout(

        title="Model Score Segmentation",

        barmode="stack",

        xaxis_title="Model Score Band",

        yaxis_title="Transactions",

        height=450
    )

    return fig
