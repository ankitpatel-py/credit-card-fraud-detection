import streamlit as st


MERCHANT_CATEGORIES = [
    "Groceries",
    "Online Retail",
    "Utilities",
    "Electronics",
    "Healthcare",
    "Restaurants",
    "Fuel",
    "Streaming",
    "Crypto Exchange",
    "Gaming",
    "Travel",
    "Gift Cards"
]

CARD_TYPES = [
    "Mastercard",
    "Visa",
    "Amex",
    "RuPay",
    "Discover"
]

AUTH_METHODS = [
    "OTP",
    "PIN",
    "3D Secure",
    "Biometric",
    "No Authentication"
]

CHANNELS = [
    "POS",
    "In-App",
    "Online",
    "ATM",
    "Contactless"
]

DEVICE_TYPES = [
    "iPhone",
    "Android Phone",
    "Tablet",
    "Windows PC",
    "POS Terminal",
    "Mac",
    "ATM Machine",
    "Smart Watch"
]


def render_transaction_form():

    with st.form(
        key="transaction_prediction_form",
        clear_on_submit=False
    ):

        # ==================================
        # SECTION 1: FINANCIAL INFORMATION
        # ==================================

        st.subheader("Financial Information")

        col1, col2 = st.columns(2)

        amount_usd = col1.number_input(
            "Transaction Amount (USD)",
            min_value=0.0,
            value=250.0,
            step=10.0
        )

        account_balance_usd = col2.number_input(
            "Account Balance (USD)",
            min_value=0.01,
            value=5000.0,
            step=100.0
        )

        st.divider()

        # ==================================
        # SECTION 2: CUSTOMER INFORMATION
        # ==================================

        st.subheader("Customer Information")

        col1, col2 = st.columns(2)

        customer_age = col1.number_input(
            "Customer Age (Years)",
            min_value=0,
            value=35,
            step=1
        )

        card_age_months = col2.number_input(
            "Card Age (Months)",
            min_value=0,
            value=48,
            step=1
        )

        st.divider()

        # ==================================
        # SECTION 3: TRANSACTION BEHAVIOUR
        # ==================================

        st.subheader("Transaction Behaviour")

        col1, col2, col3 = st.columns(3)

        hours_since_last_txn = col1.number_input(
            "Hours Since Last Transaction",
            min_value=0.0,
            value=5.0,
            step=0.5
        )

        txn_count_last_24h = col2.number_input(
            "Transactions in Last 24 Hours",
            min_value=0,
            value=3,
            step=1
        )

        distance_from_home_km = col3.number_input(
            "Distance From Home (KM)",
            min_value=0.0,
            value=5.0,
            step=1.0
        )

        st.divider()

        # ==================================
        # SECTION 4: RISK INDICATORS
        # ==================================

        st.subheader("Risk Indicators")

        col1, col2 = st.columns(2)

        cvv_retry_count = col1.number_input(
            "CVV Retry Count",
            min_value=0,
            value=0,
            step=1
        )

        velocity_score = col2.number_input(
            "Velocity Score",
            min_value=0.0,
            value=5.0,
            step=1.0
        )

        col3, col4 = st.columns(2)

        merchant_risk_score = col3.slider(
            "Merchant Risk Score",
            min_value=0.0,
            max_value=100.0,
            value=20.0,
            step=1.0
        )

        prior_disputes = col4.number_input(
            "Prior Disputes",
            min_value=0,
            value=0,
            step=1
        )

        st.divider()

        # ==================================
        # SECTION 5: TRANSACTION CONTEXT
        # ==================================

        st.subheader("Transaction Context")

        col1, col2 = st.columns(2)

        merchant_category = col1.selectbox(
            "Merchant Category",
            MERCHANT_CATEGORIES
        )

        card_type = col2.selectbox(
            "Card Type",
            CARD_TYPES
        )

        col3, col4 = st.columns(2)

        auth_method = col3.selectbox(
            "Authentication Method",
            AUTH_METHODS
        )

        channel = col4.selectbox(
            "Transaction Channel",
            CHANNELS
        )

        col5, col6, col7 = st.columns(3)

        device_type = col5.selectbox(
            "Device Type",
            DEVICE_TYPES
        )

        time_of_day_hour = col6.slider(
            "Hour of Day",
            min_value=0,
            max_value=23,
            value=12
        )

        day_of_week = col7.selectbox(
            "Day of Week (Encoded)",
            options=list(range(7)),
            help="Uses the dataset's original 0-6 encoding."
        )

        st.divider()

        # ==================================
        # SECTION 6: SECURITY INDICATORS
        # ==================================

        st.subheader("Security Indicators")

        col1, col2 = st.columns(2)

        is_foreign_transaction = col1.checkbox(
            "Foreign Transaction"
        )

        is_new_merchant = col1.checkbox(
            "New Merchant"
        )

        used_vpn = col1.checkbox(
            "VPN Detected"
        )

        ip_country_mismatch = col2.checkbox(
            "IP Country Mismatch"
        )

        billing_shipping_mismatch = col2.checkbox(
            "Billing and Shipping Mismatch"
        )

        st.divider()

        submitted = st.form_submit_button(
            "Analyze Transaction",
            type="primary"
        )

    # ======================================
    # BUILD JSON-COMPATIBLE PAYLOAD
    # ======================================

    transaction = {
        "amount_usd": float(amount_usd),

        "hours_since_last_txn": float(
            hours_since_last_txn
        ),

        "txn_count_last_24h": int(
            txn_count_last_24h
        ),

        "distance_from_home_km": float(
            distance_from_home_km
        ),

        "card_age_months": int(card_age_months),

        "customer_age": int(customer_age),

        "account_balance_usd": float(
            account_balance_usd
        ),

        "cvv_retry_count": int(cvv_retry_count),

        "velocity_score": float(velocity_score),

        "time_of_day_hour": int(time_of_day_hour),

        "day_of_week": int(day_of_week),

        "merchant_risk_score": float(
            merchant_risk_score
        ),

        "prior_disputes": int(prior_disputes),

        "merchant_category": merchant_category,

        "card_type": card_type,

        "auth_method": auth_method,

        "channel": channel,

        "device_type": device_type,

        "is_foreign_transaction": int(
            is_foreign_transaction
        ),

        "is_new_merchant": int(is_new_merchant),

        "used_vpn": int(used_vpn),

        "ip_country_mismatch": int(
            ip_country_mismatch
        ),

        "billing_shipping_mismatch": int(
            billing_shipping_mismatch
        )
    }

    return submitted, transaction
