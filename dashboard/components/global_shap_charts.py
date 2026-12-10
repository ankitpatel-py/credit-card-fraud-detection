import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


IMPORTANCE_METRICS = {

    "Overall": "mean_abs_shap",

    "Flagged": "flagged_mean_abs_shap",

    "Unflagged": "legitimate_mean_abs_shap"
}


# ==========================================
# GLOBAL FEATURE IMPORTANCE
# ==========================================

def global_importance_chart(
    result,
    top_n=15,
    group="Overall"
):

    if group not in IMPORTANCE_METRICS:

        raise ValueError("Invalid importance group")

    metric = IMPORTANCE_METRICS[group]

    df = pd.DataFrame(result["importance"])

    df = df.dropna(subset=[metric])

    if df.empty:

        raise ValueError(
            "No samples available for this group"
        )

    df = (

        df.sort_values(
            metric,
            ascending=False
        )

        .head(top_n)

        .sort_values(
            metric,
            ascending=True
        )
    )

    colors = {
        "Overall": "#2563EB",
        "Flagged": "#DC2626",
        "Unflagged": "#16A34A"
    }

    fig = px.bar(

        df,

        x=metric,

        y="transformed_feature",

        orientation="h",

        text_auto=".3f",

        hover_data=[
            "mean_shap",
            "std_shap",
            "positive_percent",
            "negative_percent"
        ],

        title=f"{group} Global Feature Importance"
    )

    fig.update_traces(
        marker_color=colors[group]
    )

    fig.update_layout(

        height=max(
            450,
            len(df) * 32
        ),

        xaxis_title="Mean Absolute SHAP Value",

        yaxis_title=None
    )

    return fig


# ==========================================
# FLAGGED VS UNFLAGGED COMPARISON
# ==========================================

def class_comparison_chart(
    result,
    top_n=15
):

    if (
        result["flagged_count"] == 0
        or result["legitimate_count"] == 0
    ):

        raise ValueError(
            "Both predicted classes are required"
        )

    df = pd.DataFrame(
        result["importance"]
    ).head(top_n)

    df = df.sort_values(
        "mean_abs_shap",
        ascending=True
    )

    fig = go.Figure()

    fig.add_trace(
        go.Bar(

            name="Flagged",

            x=df["flagged_mean_abs_shap"],

            y=df["transformed_feature"],

            orientation="h",

            marker_color="#DC2626"
        )
    )

    fig.add_trace(
        go.Bar(

            name="Unflagged",

            x=df["legitimate_mean_abs_shap"],

            y=df["transformed_feature"],

            orientation="h",

            marker_color="#16A34A"
        )
    )

    fig.update_layout(

        barmode="group",

        title="Class-Specific Feature Importance",

        xaxis_title="Mean Absolute SHAP Value",

        yaxis_title=None,

        height=max(
            500,
            len(df) * 42
        )
    )

    return fig


# ==========================================
# SIGNED MEAN SHAP
# ==========================================

def signed_influence_chart(
    result,
    top_n=15
):

    df = pd.DataFrame(
        result["importance"]
    )

    df["absolute_signed_mean"] = (
        df["mean_shap"].abs()
    )

    df = (

        df.sort_values(
            "absolute_signed_mean",
            ascending=False
        )

        .head(top_n)

        .sort_values(
            "mean_shap",
            ascending=True
        )
    )

    df["direction"] = df["mean_shap"].apply(

        lambda value:

        "Increases Score"

        if value > 0

        else "Decreases Score"

        if value < 0

        else "Neutral"
    )

    fig = px.bar(

        df,

        x="mean_shap",

        y="transformed_feature",

        orientation="h",

        color="direction",

        color_discrete_map={

            "Increases Score": "#DC2626",

            "Decreases Score": "#2563EB",

            "Neutral": "#64748B"
        },

        title="Average Directional Influence",

        text_auto=".3f"
    )

    fig.add_vline(
        x=0,
        line_color="#94A3B8"
    )

    fig.update_layout(

        height=max(
            450,
            len(df) * 32
        ),

        xaxis_title="Mean Signed SHAP Value",

        yaxis_title=None,

        legend_title="Influence"
    )

    return fig
