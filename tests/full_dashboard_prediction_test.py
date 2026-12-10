import requests

from streamlit.testing.v1 import AppTest

from dashboard.config import API_BASE_URL


assert API_BASE_URL == "http://fraud-api-test:8001"


def get_summary():

    response = requests.get(
        API_BASE_URL + "/analytics/summary",
        timeout=30
    )

    response.raise_for_status()

    return response.json()


def check_exceptions(app):

    for error in app.exception:
        print("EXCEPTION:", error.message)

    assert len(app.exception) == 0


print("\nFULL DASHBOARD PREDICTION TEST")
print("=" * 65)

before = get_summary()

print("Transactions before:",
      before["total_transactions"])

# TEST 1: Load complete application

app = AppTest.from_file(
    "/app/dashboard/app.py",
    default_timeout=60
)

app.run()

check_exceptions(app)

print("PASS: Complete application loaded")

# TEST 2: Navigate to Live Prediction

navigation = app.sidebar.radio[0]

navigation.set_value("Live Prediction").run()

check_exceptions(app)

assert any(
    title.value == "Live Transaction Prediction"
    for title in app.title
)

print("PASS: Live Prediction page routing")

# TEST 3: Find submission button

button = next(
    button
    for button in app.button
    if button.label == "Analyze Transaction"
)

print("PASS: Analyze Transaction button found")

# TEST 4: Submit transaction

button.click().run(timeout=60)

check_exceptions(app)

print("PASS: Submission executed without exceptions")

# Display any application errors

for error in app.error:

    print("APPLICATION ERROR:", error.value)

assert len(app.error) == 0

# TEST 5: Verify session state

result = app.session_state["live_prediction_result"]

print("\nPREDICTION RESULT:")
print(result)

assert "fraud_probability" in result
assert "is_fraud" in result
assert "prediction" in result

print("PASS: Prediction stored in session state")

# TEST 6: Verify database persistence

after = get_summary()

txn_change = (
    after["total_transactions"]
    - before["total_transactions"]
)

pred_change = (
    after["total_predictions"]
    - before["total_predictions"]
)

print("\nTransactions added:", txn_change)
print("Predictions added:", pred_change)

assert txn_change == 1, (
    f"Expected 1 transaction, received {txn_change}"
)

assert pred_change == 1, (
    f"Expected 1 prediction, received {pred_change}"
)

print("PASS: Database persistence")

print("\nALL 6 FULL DASHBOARD TESTS PASSED")
