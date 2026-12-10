import streamlit as st
import pandas as pd

from dashboard.api_client import APIError


def render_transaction_details(client, key):

    st.subheader("Transaction Lookup")

    with st.form(
        key=f"{key}_lookup_form"
    ):

        transaction_id = st.number_input(

            "Database Transaction ID",

            min_value=1,

            value=1,

            step=1
        )

        submitted = st.form_submit_button(
            "Find Transaction",
            type="primary"
        )

    result_key = f"{key}_lookup_result"

    if submitted:

        st.session_state.pop(
            result_key,
            None
        )

        try:

            transaction = (
                client.transaction_detail(
                    int(transaction_id)
                )
            )

            st.session_state[
                result_key
            ] = transaction

        except APIError as exc:

            st.error(str(exc))

    transaction = st.session_state.get(
        result_key
    )

    if transaction is None:

        return

    st.success(
        f"Transaction #{transaction['id']} found"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Transaction ID",
        transaction["id"],
        border=True
    )

    col2.metric(
        "Amount",
        f"${float(transaction['amount_usd']):,.2f}",
        border=True
    )

    col3.metric(
        "Merchant",
        transaction["merchant_category"],
        border=True
    )

    created_at = pd.to_datetime(
        transaction["created_at"],
        utc=True
    ).tz_convert("Asia/Kolkata")

    st.write(
        "**Channel:**",
        transaction["channel"]
    )

    st.write(
        "**Created At (IST):**",
        created_at.strftime(
            "%d %b %Y, %I:%M:%S %p"
        )
    )

    st.write(
        "**Request ID:**",
        transaction["request_id"]
    )

    with st.expander("Raw Transaction Record"):

        st.json(transaction)

    if st.button(
        "Clear Transaction Details",
        key=f"{key}_clear_lookup"
    ):

        st.session_state.pop(
            result_key,
            None
        )

        st.rerun()
