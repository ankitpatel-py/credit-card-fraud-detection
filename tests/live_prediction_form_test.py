from streamlit.testing.v1 import AppTest

script = """
import streamlit as st

from dashboard.components.transaction_form import (
    render_transaction_form
)

submitted, transaction = render_transaction_form()

if submitted:

    st.session_state["test_submission"] = transaction

    st.success("FORM_SUBMISSION_SUCCESS")
"""

app = AppTest.from_string(
    script,
    default_timeout=30
)

app.run()

assert len(app.exception) == 0

print("PASS: Transaction form renders")

button = next(
    button for button in app.button
    if button.label == "Analyze Transaction"
)

print("PASS: Submission button available")

button.click().run()

assert len(app.exception) == 0

transaction = app.session_state["test_submission"]

assert len(transaction) == 23

print("PASS: Form submission detected")
print("PASS: All 23 features submitted")

assert transaction["amount_usd"] == 250.0

print("PASS: Default transaction amount")

assert isinstance(transaction["used_vpn"], int)

print("PASS: Binary feature conversion")

print("\\nALL 6 TRANSACTION FORM TESTS PASSED")
