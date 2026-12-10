from dashboard.components.explanation_panel import render_live_explanation
import streamlit as st

from dashboard.api_client import APIError

from dashboard.components.transaction_form import (
    render_transaction_form
)

from dashboard.components.prediction_result import (
    render_prediction_result
)


def render(client):

    st.title("Live Transaction Prediction")

    st.caption(
        "Analyze an individual credit card "
        "transaction using the deployed "
        "LightGBM model."
    )

    st.info(
        "Every successfully submitted transaction "
        "will be stored in PostgreSQL. "
        "Use demonstration data only."
    )

    submitted, transaction = (
        render_transaction_form()
    )

    if submitted:

        # Remove outdated results before a new request

        st.session_state.pop(
            "live_prediction_result",
            None
        )

        st.session_state.pop(
            "live_prediction_input",
            None
        )

        try:

            with st.spinner(
                "Analyzing transaction..."
            ):

                result = client.predict(
                    transaction
                )

            st.session_state[
                "live_prediction_result"
            ] = result

            st.session_state[
                "live_prediction_input"
            ] = transaction.copy()

            st.toast(
                "Prediction completed and stored."
            )

        except APIError as exc:

            st.error(str(exc))

            st.warning(
                "If the request timed out, check "
                "transaction history before retrying. "
                "The database operation may have completed."
            )

    # Display previous successful result

    result = st.session_state.get(
        "live_prediction_result"
    )

    if result is not None:

        st.divider()

        render_prediction_result(result)

        render_live_explanation(
            client,
            st.session_state["live_prediction_input"],
            result
        )

        with st.expander(
            "View Last Submitted Transaction"
        ):

            st.json(
                st.session_state[
                    "live_prediction_input"
                ]
            )

        if st.button("Clear Displayed Result"):

            st.session_state.pop(
                "live_prediction_result",
                None
            )

            st.session_state.pop(
                "live_prediction_input",
                None
            )

            st.rerun()
