import streamlit as st
import plotly.graph_objects as go

from dashboard.config import COLORS


def create_fraud_gauge(score, threshold):

    score_percent = score * 100
    threshold_percent = threshold * 100

    is_flagged = score >= threshold

    color = (
        COLORS["fraud"]
        if is_flagged
        else COLORS["legitimate"]
    )

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",

            value=score_percent,

            number={
                "suffix": "%",
                "valueformat": ".4f"
            },

            title={
                "text": "Model Fraud Score"
            },

            gauge={
                "axis": {
                    "range": [0, 100]
                },

                "bar": {
                    "color": color
                },

                "steps": [
                    {
                        "range": [
                            0,
                            threshold_percent
                        ],
                        "color": "rgba(22,163,74,0.25)"
                    },
                    {
                        "range": [
                            threshold_percent,
                            100
                        ],
                        "color": "rgba(220,38,38,0.15)"
                    }
                ],

                "threshold": {
                    "line": {
                        "color": "#F59E0B",
                        "width": 4
                    },

                    "thickness": 0.85,

                    "value": threshold_percent
                }
            }
        )
    )

    fig.update_layout(
        height=320,

        margin=dict(
            l=30,
            r=30,
            t=70,
            b=20
        )
    )

    return fig


def render_prediction_result(result):

    score = result["fraud_probability"]

    threshold = result["threshold"]

    is_fraud = result["is_fraud"]

    st.subheader("Prediction Result")

    if is_fraud == 1:

        st.error(
            "Fraud Alert — Transaction flagged "
            "for further investigation."
        )

    else:

        st.success(
            "Legitimate — Transaction was not "
            "flagged by the model."
        )

    st.plotly_chart(
        create_fraud_gauge(
            score,
            threshold
        ),
        width="stretch"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Fraud Score",
        f"{score * 100:.4f}%",
        border=True
    )

    col2.metric(
        "Decision Threshold",
        f"{threshold * 100:.4f}%",
        border=True
    )

    col3.metric(
        "Classification",
        result["prediction"],
        border=True
    )

    st.divider()

    st.subheader("Model Details")

    col4, col5 = st.columns(2)

    col4.metric(
        "Model",
        result["model"]
    )

    col5.metric(
        "Model Version",
        result["model_version"]
    )

    st.write("**Decision explanation:**")

    if is_fraud:

        st.write(
            f"The model score of {score * 100:.4f}% "
            f"is greater than or equal to the "
            f"decision threshold of "
            f"{threshold * 100:.4f}%."
        )

    else:

        st.write(
            f"The model score of {score * 100:.4f}% "
            f"is below the decision threshold of "
            f"{threshold * 100:.4f}%."
        )

    st.caption(
        "This is an uncalibrated model score. "
        "A fraud alert is not proof of fraud, "
        "and a legitimate prediction does not "
        "guarantee transaction safety."
    )

    with st.expander("View Raw API Response"):

        st.json(result)
