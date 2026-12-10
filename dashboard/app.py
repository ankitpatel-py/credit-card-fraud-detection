from dashboard.views import model_monitoring
from dashboard.views import risk_analytics
import streamlit as st
from dashboard.views import fraud_investigation
from dashboard.views import transaction_history
from dashboard.views import batch_prediction
from dashboard.views import live_prediction

from dashboard.config import (
    APP_TITLE,
    APP_VERSION,
    API_BASE_URL
)

from dashboard.api_client import (
    FraudAPIClient,
    APIError
)

from dashboard.views import (
    overview,
    model_information
)


st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


def main():

    client = FraudAPIClient()

    # Sidebar

    with st.sidebar:

        st.title("🛡️ Fraud Detection")

        st.caption(
            f"Application v{APP_VERSION}"
        )

        st.divider()

        st.subheader("Navigation")

        page = st.radio(
            "Select a page",
            options=[
                "Overview",
                "Live Prediction",
                "Batch Prediction",
                "Transaction History",
                "Fraud Investigation",
                "Risk Analytics", "Model Monitoring", "Model Information"
            ],
            label_visibility="collapsed"
        )

        st.divider()

        st.subheader("System Status")

        try:

            health = client.health()

            if health.get("model_loaded"):

                st.success("ML Model Online")

            else:

                st.error("ML Model Unavailable")

            if health.get("database_connected"):

                st.success("Database Connected")

            else:

                st.error("Database Unavailable")

            st.success("API Connected")

        except APIError as exc:

            st.error(str(exc))
            st.stop()

        st.caption(
            f"Backend: {API_BASE_URL}"
        )

        st.divider()

        st.caption(
            "Credit Card Fraud Detection System"
        )


    # Page routing

    try:

        if page == "Overview":

            overview.render(client)

        elif page == "Live Prediction":

            live_prediction.render(client)

        elif page == "Batch Prediction":

            batch_prediction.render(client)

        elif page == "Transaction History":

            transaction_history.render(client)

        elif page == "Fraud Investigation":

            fraud_investigation.render(client)

        elif page == "Risk Analytics":
            risk_analytics.render(client)

        elif page == "Model Monitoring":
            model_monitoring.render(client)

        elif page == "Model Information":

            model_information.render(client)

        else:

            st.title(page)

            st.info(
                "This page will be implemented "
                "in the next lesson."
            )

    except APIError as exc:

        st.error(str(exc))


if __name__ == "__main__":
    main()
