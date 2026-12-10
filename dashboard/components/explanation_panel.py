import hashlib
import json
import math

import streamlit as st

from dashboard.api_client import APIError

from dashboard.components.shap_charts import (
    render_shap_explanation
)


def render_live_explanation(
    client,
    transaction,
    prediction
):

    st.divider()

    identity = hashlib.sha256(
        json.dumps(
            {
                "transaction": transaction,
                "prediction": prediction
            },
            sort_keys=True
        ).encode()
    ).hexdigest()

    cache_key = "live_shap_result"

    if st.button(
        "Explain This Prediction",
        key="explain_live_prediction"
    ):

        st.session_state.pop(
            cache_key,
            None
        )

        try:

            with st.spinner(
                "Calculating SHAP contributions..."
            ):

                result = client.explain(transaction)

            compatible = (
                result["model"] == prediction["model"]

                and result["model_version"]
                == prediction["model_version"]

                and result["is_fraud"]
                == prediction["is_fraud"]

                and math.isclose(
                    result["threshold"],
                    prediction["threshold"],
                    abs_tol=1e-12,
                    rel_tol=0
                )

                and math.isclose(
                    result["fraud_probability"],
                    prediction["fraud_probability"],
                    abs_tol=1e-6,
                    rel_tol=1e-6
                )
            )

            if not compatible:

                st.error(
                    "Explanation differs from "
                    "the original prediction."
                )

            else:

                st.session_state[cache_key] = {
                    "identity": identity,
                    "result": result
                }

        except APIError as exc:

            st.error(str(exc))

    cached = st.session_state.get(cache_key)

    if (
        cached is not None
        and cached["identity"] == identity
    ):

        render_shap_explanation(
            cached["result"],
            key="live_shap"
        )


def render_alert_explanation(client, alert_id):

    st.divider()

    st.subheader("Model Explanation")

    cache_key = "historical_shap_result"

    if st.button(
        "Explain Fraud Alert",
        key=f"explain_alert_{alert_id}"
    ):

        st.session_state.pop(
            cache_key,
            None
        )

        try:

            with st.spinner(
                "Calculating SHAP contributions..."
            ):

                result = client.explain_alert(
                    alert_id
                )

            st.session_state[cache_key] = {
                "alert_id": alert_id,
                "result": result
            }

        except APIError as exc:

            st.error(str(exc))

    cached = st.session_state.get(cache_key)

    if (
        cached is not None
        and cached["alert_id"] == alert_id
    ):

        render_shap_explanation(
            cached["result"],
            key=f"alert_shap_{alert_id}"
        )
