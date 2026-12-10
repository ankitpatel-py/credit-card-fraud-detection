import pandas as pd
import streamlit as st

import plotly.express as px
import plotly.graph_objects as go


def contribution_chart(explanation, top_n=15):

    df = pd.DataFrame(
        explanation["contributions"]
    ).head(top_n)

    df = df.sort_values(
        "absolute_importance",
        ascending=True
    )

    fig = px.bar(
        df,
        x="shap_value",
        y="feature",
        orientation="h",
        color="direction",

        color_discrete_map={
            "increases_score": "#DC2626",
            "decreases_score": "#2563EB",
            "neutral": "#64748B"
        },

        hover_data=[
            "transformed_value",
            "absolute_importance"
        ],

        title="Local SHAP Feature Contributions"
    )

    fig.add_vline(
        x=0,
        line_color="#94A3B8"
    )

    fig.update_layout(
        height=max(450, top_n * 28),

        xaxis_title="SHAP Contribution (Log-Odds)",

        yaxis_title=None,

        legend_title="Model Influence"
    )

    return fig


def waterfall_chart(explanation, top_n=10):

    contributions = explanation["contributions"]

    top = contributions[:top_n]
    remaining = contributions[top_n:]

    names = ["Baseline"]

    values = [
        explanation["base_value"]
    ]

    measures = ["absolute"]

    for item in top:

        names.append(item["feature"])

        values.append(item["shap_value"])

        measures.append("relative")

    if remaining:

        names.append(
            f"Other {len(remaining)} features"
        )

        values.append(
            sum(
                item["shap_value"]
                for item in remaining
            )
        )

        measures.append("relative")

    names.append("Final Raw Margin")

    values.append(0)

    measures.append("total")

    fig = go.Figure(
        go.Waterfall(
            orientation="v",

            measure=measures,

            x=names,

            y=values,

            increasing={
                "marker": {
                    "color": "#DC2626"
                }
            },

            decreasing={
                "marker": {
                    "color": "#2563EB"
                }
            },

            totals={
                "marker": {
                    "color": "#64748B"
                }
            },

            connector={
                "line": {
                    "color": "#94A3B8"
                }
            }
        )
    )

    fig.update_layout(
        title="SHAP Waterfall Explanation",

        height=550,

        yaxis_title="Raw Margin (Log-Odds)",

        showlegend=False
    )

    fig.update_xaxes(tickangle=-40)

    return fig


def render_shap_explanation(
    explanation,
    key="shap"
):

    st.subheader("Explainable AI — TreeSHAP")

    st.caption(
        "Red contributions increase the model score. "
        "Blue contributions decrease it."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Baseline Margin",
        f"{explanation['base_value']:.6f}",
        border=True
    )

    col2.metric(
        "Final Raw Margin",
        f"{explanation['raw_margin']:.6f}",
        border=True
    )

    col3.metric(
        "Reconstructed Score",
        f"{explanation['reconstructed_probability'] * 100:.4f}%",
        border=True
    )

    if (
        explanation["margin_error"] < 1e-5
        and explanation["score_error"] < 1e-6
    ):

        st.success(
            "Mathematical reconstruction verified."
        )

    else:

        st.warning(
            "Unexpected reconstruction error."
        )

    top_n = st.slider(
        "Number of Features to Display",

        min_value=1,

        max_value=explanation["feature_count"],

        value=min(
            15,
            explanation["feature_count"]
        ),

        key=f"{key}_top_features"
    )

    st.plotly_chart(
        contribution_chart(
            explanation,
            top_n
        ),

        width="stretch",

        key=f"{key}_contribution_chart"
    )

    st.plotly_chart(
        waterfall_chart(
            explanation,
            min(top_n, 15)
        ),

        width="stretch",

        key=f"{key}_waterfall_chart"
    )

    st.subheader("Feature Contribution Details")

    df = pd.DataFrame(
        explanation["contributions"]
    )

    st.dataframe(
        df,

        hide_index=True,

        width="stretch",

        column_config={
            "shap_value":
                st.column_config.NumberColumn(
                    "SHAP Value",
                    format="%.6f"
                ),

            "transformed_value":
                st.column_config.NumberColumn(
                    "Transformed Value",
                    format="%.6f"
                )
        }
    )

    st.download_button(
        "Download SHAP Contributions",

        data=df.to_csv(
            index=False
        ).encode("utf-8"),

        file_name="shap_explanation.csv",

        mime="text/csv",

        key=f"{key}_download"
    )

    with st.expander("Mathematical Verification"):

        st.write(
            "Original raw margin:",
            explanation["raw_margin"]
        )

        st.write(
            "Reconstructed margin:",
            explanation["reconstructed_margin"]
        )

        st.write(
            "Margin reconstruction error:",
            explanation["margin_error"]
        )

        st.write(
            "Score reconstruction error:",
            explanation["score_error"]
        )

    st.info(
        "SHAP values explain model behaviour, "
        "not causality or proof of fraud. "
        "The displayed feature values are "
        "preprocessed model inputs."
    )
