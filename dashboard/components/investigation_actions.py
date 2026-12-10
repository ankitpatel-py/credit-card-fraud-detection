from dashboard.components.explanation_panel import render_alert_explanation
import streamlit as st

from dashboard.api_client import APIError

from dashboard.components.investigation_utils import (
    allowed_transitions
)

from dashboard.components.prediction_result import (
    create_fraud_gauge
)


def render_investigation_case(
    client,
    record
):

    alert = record["alert"]

    prediction = record["prediction"]

    transaction = record["transaction"]

    alert_id = alert["id"]

    status = alert["status"]

    st.subheader(
        f"Investigation Case #{alert_id}"
    )

    if status == "OPEN":

        st.warning("OPEN — Awaiting investigation")

    elif status == "UNDER_REVIEW":

        st.info("UNDER REVIEW — Investigation ongoing")

    elif status == "CONFIRMED":

        st.error("CONFIRMED — Recorded as fraud")

    else:

        st.success("DISMISSED — Investigation closed")

    col1, col2 = st.columns(2)

    with col1:

        st.plotly_chart(

            create_fraud_gauge(
                prediction["fraud_probability"],
                prediction["threshold"]
            ),

            width="stretch"
        )

    with col2:

        st.metric(
            "Transaction Amount",
            f"${float(transaction['amount_usd']):,.2f}",
            border=True
        )

        st.write(
            "**Transaction ID:**",
            transaction["id"]
        )

        st.write(
            "**Prediction ID:**",
            prediction["id"]
        )

        st.write(
            "**Merchant:**",
            transaction["merchant_category"]
        )

        st.write(
            "**Channel:**",
            transaction["channel"]
        )

        st.write(
            "**Model:**",
            prediction["model_name"]
        )

        st.write(
            "**Model Version:**",
            prediction["model_version"]
        )

    st.divider()

    st.subheader("Investigation Actions")

    transitions = allowed_transitions(status)

    if not transitions:

        st.info(
            "This investigation is closed. "
            "Further status changes are not allowed."
        )

    else:

        with st.form(
            key=f"investigation_form_{alert_id}_{status}"
        ):

            new_status = st.selectbox(

                "Next Investigation Status",

                options=list(transitions),

                format_func=lambda s: (
                    s.replace("_", " ").title()
                )
            )

            acknowledge = st.checkbox(

                "I have reviewed this demonstration "
                "case and approve the selected action."
            )

            submitted = st.form_submit_button(
                "Update Investigation",
                type="primary"
            )

        if submitted:

            if not acknowledge:

                st.warning(
                    "Confirm that you reviewed "
                    "the case before proceeding."
                )

            else:

                try:

                    client.update_alert(
                        alert_id,
                        new_status
                    )

                    st.session_state[
                        "investigation_message"
                    ] = (
                        f"Alert #{alert_id} updated "
                        f"to {new_status}."
                    )

                    st.rerun()

                except APIError as exc:

                    st.error(str(exc))

                    st.warning(
                        "Refresh the investigation "
                        "before trying again."
                    )

    with st.expander(
        "View Complete Investigation Record"
    ):

        st.json(record)

    st.caption(
        "Investigation actions update the fraud alert "
        "status only. Original model predictions "
        "remain unchanged."
    )

    render_alert_explanation(client, alert_id)
