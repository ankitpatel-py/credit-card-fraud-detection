import pandas as pd

import plotly.express as px
import plotly.graph_objects as go


STATUS_COLORS = {

    "STABLE": "#16A34A",

    "MODERATE": "#EAB308",

    "SIGNIFICANT": "#DC2626"
}


# ==========================================
# FEATURE DRIFT RANKING
# ==========================================

def drift_ranking_chart(
    features,
    top_n=15
):

    df = pd.DataFrame(features)

    if df.empty:

        raise ValueError(
            "No drift features available"
        )

    df = (

        df.sort_values(
            "psi",
            ascending=False
        )

        .head(top_n)

        .sort_values(
            "psi",
            ascending=True
        )
    )

    fig = px.bar(

        df,

        x="psi",

        y="feature",

        orientation="h",

        color="status",

        color_discrete_map=STATUS_COLORS,

        text_auto=".3f",

        hover_data=[
            "feature_type",
            "ks_statistic"
        ],

        title="Feature Drift Ranking"
    )

    fig.add_vline(

        x=0.10,

        line_dash="dash",

        line_color="#EAB308",

        annotation_text="Moderate"
    )

    fig.add_vline(

        x=0.25,

        line_dash="dash",

        line_color="#DC2626",

        annotation_text="Significant"
    )

    fig.update_layout(

        height=max(450, len(df) * 35),

        xaxis_title="Population Stability Index",

        yaxis_title=None,

        legend_title="Drift Severity"
    )

    fig.update_xaxes(

        range=[
            0,
            max(0.35, df["psi"].max() * 1.15)
        ]
    )

    return fig


# ==========================================
# DRIFT SEVERITY DISTRIBUTION
# ==========================================

def severity_chart(report):

    labels = [
        "Stable",
        "Moderate",
        "Significant"
    ]

    values = [
        report["stable_count"],
        report["moderate_count"],
        report["significant_count"]
    ]

    fig = go.Figure(

        go.Pie(

            labels=labels,

            values=values,

            hole=0.60,

            marker_colors=[

                STATUS_COLORS["STABLE"],

                STATUS_COLORS["MODERATE"],

                STATUS_COLORS["SIGNIFICANT"]
            ],

            textinfo="label+value"
        )
    )

    fig.update_layout(

        title="Drift Severity Distribution",

        height=400
    )

    return fig


# ==========================================
# REFERENCE VS CURRENT DISTRIBUTION
# ==========================================

def distribution_chart(feature):

    distribution = feature["distribution"]

    labels = distribution["labels"]

    reference = distribution["reference_percent"]

    current = distribution["current_percent"]

    fig = go.Figure()

    fig.add_trace(

        go.Bar(

            name="Reference",

            x=labels,

            y=reference,

            marker_color="#2563EB",

            hovertemplate=(
                "%{x}<br>"
                "Reference: %{y:.2f}%"
                "<extra></extra>"
            )
        )
    )

    fig.add_trace(

        go.Bar(

            name="Current",

            x=labels,

            y=current,

            marker_color="#F97316",

            hovertemplate=(
                "%{x}<br>"
                "Current: %{y:.2f}%"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(

        title=(
            f"Distribution Comparison — "
            f"{feature['feature']}"
        ),

        barmode="group",

        height=450,

        xaxis_title="Feature Values / Bins",

        yaxis_title="Observations (%)"
    )

    fig.update_xaxes(

        type="category",

        tickangle=-35
    )

    fig.update_yaxes(
        rangemode="tozero"
    )

    return fig


# ==========================================
# PREDICTION ALERT RATE COMPARISON
# ==========================================

def alert_rate_chart(prediction):

    fig = go.Figure(

        go.Bar(

            x=["Reference", "Current"],

            y=[

                prediction[
                    "reference_alert_rate_percent"
                ],

                prediction[
                    "current_alert_rate_percent"
                ]
            ],

            marker_color=[
                "#2563EB",
                "#F97316"
            ],

            texttemplate="%{y:.2f}%",

            textposition="auto"
        )
    )

    fig.update_layout(

        title="Reference vs Current Alert Rate",

        height=400,

        yaxis_title="Alert Rate (%)",

        showlegend=False
    )

    fig.update_yaxes(
        range=[0, 100]
    )

    return fig
