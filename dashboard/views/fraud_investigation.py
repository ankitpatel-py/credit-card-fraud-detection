import streamlit as st

from dashboard.api_client import APIError

from dashboard.components.pagination import (
    render_pagination
)

from dashboard.components.history_utils import (
    export_csv
)

from dashboard.components.charts import (
    investigation_status
)

from dashboard.components.investigation_utils import (
    prepare_alerts,
    investigation_metrics
)

from dashboard.components.investigation_actions import (
    render_investigation_case
)


def render(client):

    st.title("Fraud Investigation Center")

    st.caption(
        "Review and manage model-generated "
        "fraud alerts."
    )

    st.warning(
        "Development prototype. Use demonstration "
        "transactions only. A model score alone "
        "does not establish actual fraud."
    )

    message = st.session_state.pop(
        "investigation_message",
        None
    )

    if message:

        st.success(message)

    if st.button("Refresh Investigations"):

        st.rerun()

    # ======================================
    # GLOBAL METRICS
    # ======================================

    summary = client.analytics_summary()

    metrics = investigation_metrics(summary)

    row1 = st.columns(4)

    row1[0].metric(
        "Open Alerts",
        summary["open_alerts"],
        border=True
    )

    row1[1].metric(
        "Under Review",
        summary["under_review_alerts"],
        border=True
    )

    row1[2].metric(
        "Confirmed",
        summary["confirmed_alerts"],
        border=True
    )

    row1[3].metric(
        "Dismissed",
        summary["dismissed_alerts"],
        border=True
    )

    row2 = st.columns(3)

    row2[0].metric(
        "Pending Investigations",
        metrics["pending"],
        border=True
    )

    row2[1].metric(
        "Resolution Rate",
        f"{metrics['resolution_rate']:.2f}%",
        border=True
    )

    confirmation = metrics[
        "confirmation_rate"
    ]

    row2[2].metric(
        "Resolved Alert Confirmation Rate",

        (
            f"{confirmation:.2f}%"
            if confirmation is not None
            else "N/A"
        ),

        border=True
    )

    st.plotly_chart(
        investigation_status(summary),
        width="stretch"
    )

    st.divider()

    # ======================================
    # ALERT QUEUE
    # ======================================

    st.subheader("Investigation Queue")

    col1, col2 = st.columns(2)

    status = col1.selectbox(

        "Alert Status",

        options=[
            "All",
            "OPEN",
            "UNDER_REVIEW",
            "CONFIRMED",
            "DISMISSED"
        ],

        index=1
    )

    sorting = col2.selectbox(

        "Sort Entire Queue By",

        options=[
            "Highest Fraud Score",
            "Newest First",
            "Oldest First",
            "Highest Amount"
        ]
    )

    sort_map = {

        "Highest Fraud Score": "highest_score",

        "Newest First": "newest",

        "Oldest First": "oldest",

        "Highest Amount": "highest_amount"
    }

    count_map = {

        "All": metrics["total"],

        "OPEN": summary["open_alerts"],

        "UNDER_REVIEW":
            summary["under_review_alerts"],

        "CONFIRMED":
            summary["confirmed_alerts"],

        "DISMISSED":
            summary["dismissed_alerts"]
    }

    limit, offset = render_pagination(

        count_map[status],

        key=f"investigation_queue_{status}"
    )

    records = client.investigation_queue(

        limit=limit,

        offset=offset,

        status=(
            None
            if status == "All"
            else status
        ),

        sort_by=sort_map[sorting]
    )

    df = prepare_alerts(records)

    if not df.empty:

        st.dataframe(

            df[[
                "alert_id",
                "transaction_id",
                "fraud_score_percent",
                "amount_usd",
                "merchant_category",
                "status",
                "created_at"
            ]],

            hide_index=True,

            width="stretch",

            column_config={

                "alert_id": "Alert ID",

                "transaction_id": "Transaction ID",

                "fraud_score_percent":
                    st.column_config.ProgressColumn(

                        "Fraud Score (%)",

                        min_value=0,

                        max_value=100,

                        format="%.4f%%"
                    ),

                "amount_usd":
                    st.column_config.NumberColumn(
                        "Amount (USD)",
                        format="$%.2f"
                    ),

                "merchant_category": "Merchant",

                "status": "Status",

                "created_at":
                    st.column_config.DatetimeColumn(
                        "Created At (IST)",
                        timezone="Asia/Kolkata"
                    )
            }
        )

        st.download_button(

            "Download Current Alert Page",

            data=export_csv(df),

            file_name="fraud_investigations.csv",

            mime="text/csv"
        )

    else:

        st.info(
            "No alerts match the selected filter."
        )

    st.divider()

    # ======================================
    # INDIVIDUAL INVESTIGATION
    # ======================================

    st.subheader("Select Investigation")

    selected_alert = None

    if not df.empty:

        selected_alert = st.selectbox(

            "Select an Alert From Current Page",

            options=df["alert_id"].tolist(),

            key="investigation_selected_alert"
        )

    lookup_enabled = st.checkbox(
        "Look up a specific Alert ID",
        value=df.empty
    )

    if lookup_enabled:

        with st.form(
            key="alert_lookup_form"
        ):

            lookup_id = st.number_input(

                "Alert ID",

                min_value=1,

                step=1
            )

            submitted = st.form_submit_button(
                "Find Alert"
            )

        if submitted:

            st.session_state[
                "investigation_lookup_id"
            ] = int(lookup_id)

        selected_alert = st.session_state.get(
            "investigation_lookup_id"
        )

    if selected_alert is None:

        return

    try:

        record = client.investigation_details(
            int(selected_alert)
        )

        render_investigation_case(
            client,
            record
        )

    except APIError as exc:

        st.error(str(exc))
