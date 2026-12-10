import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dashboard.config import COLORS


def prediction_distribution(summary):

    labels = [
        "Legitimate",
        "Flagged"
    ]

    values = [
        summary["legitimate_predictions"],
        summary["fraud_predictions"]
    ]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.65,
                marker=dict(
                    colors=[
                        COLORS["legitimate"],
                        COLORS["fraud"]
                    ]
                ),
                textinfo="percent"
            )
        ]
    )

    fig.add_annotation(
        text=f"{summary['total_predictions']:,}",
        x=0.5,
        y=0.5,
        font_size=28,
        showarrow=False
    )

    fig.update_layout(
        title="Prediction Distribution",
        height=350,
        margin=dict(
            l=20, r=20,
            t=50, b=20
        ),
        legend=dict(
            orientation="h",
            y=-0.1
        )
    )

    return fig


def investigation_status(summary):

    df = pd.DataFrame({
        "Status": [
            "Open",
            "Under Review",
            "Confirmed",
            "Dismissed"
        ],

        "Count": [
            summary["open_alerts"],
            summary["under_review_alerts"],
            summary["confirmed_alerts"],
            summary["dismissed_alerts"]
        ]
    })

    fig = px.bar(
        df,
        x="Count",
        y="Status",
        orientation="h",
        color="Status",
        text="Count",
        color_discrete_map={
            "Open": COLORS["warning"],
            "Under Review": COLORS["under_review"],
            "Confirmed": COLORS["fraud"],
            "Dismissed": COLORS["dismissed"]
        }
    )

    fig.update_layout(
        title="Fraud Investigation Status",
        showlegend=False,
        height=350,
        margin=dict(
            l=20, r=20,
            t=50, b=20
        ),
        xaxis_title="Number of Alerts",
        yaxis_title=None
    )

    fig.update_xaxes(
        rangemode="tozero",
        dtick=1
    )

    return fig


def fraud_score_distribution(
    predictions,
    threshold
):

    df = pd.DataFrame(predictions)

    df["fraud_score_percent"] = (
        df["fraud_probability"] * 100
    )

    fig = px.histogram(
        df,
        x="fraud_score_percent",
        nbins=30,
        color="prediction",
        barmode="overlay",
        opacity=0.75,
        color_discrete_map={
            "Legitimate": COLORS["legitimate"],
            "Fraud Alert": COLORS["fraud"]
        }
    )

    fig.add_vline(
        x=threshold * 100,
        line_dash="dash",
        line_color=COLORS["warning"],
        annotation_text="Current Threshold"
    )

    fig.update_layout(
        title="Recent Fraud Score Distribution",
        xaxis_title="Fraud Score (%)",
        yaxis_title="Predictions",
        height=350
    )

    return fig


def transaction_volume_chart(transactions):

    df = pd.DataFrame(transactions)

    df["created_at"] = pd.to_datetime(
        df["created_at"],
        utc=True
    )

    df["amount_usd"] = pd.to_numeric(
        df["amount_usd"]
    )

    df["date"] = df[
        "created_at"
    ].dt.date

    daily = (
        df.groupby("date", as_index=False)
        ["amount_usd"]
        .sum()
        .sort_values("date")
    )

    fig = px.line(
        daily,
        x="date",
        y="amount_usd",
        markers=True
    )

    fig.update_traces(
        line_color=COLORS["primary"],
        line_width=3
    )

    fig.update_layout(
        title="Recent Transaction Volume",
        xaxis_title="Date (UTC)",
        yaxis_title="Amount (USD)",
        height=350
    )

    return fig
