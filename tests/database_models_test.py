import json
import uuid

from datetime import datetime, timezone
from decimal import Decimal

import pandas as pd
import numpy as np

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from database.connection import SessionLocal, engine

from database.models import (
    Transaction,
    Prediction,
    FraudAlert
)

from src.config import (
    DATA_DIR,
    REPORT_DIR,
    INPUT_FEATURES
)

from src.predictor import FraudPredictor
from api.schemas import TransactionInput


def main():

    print("\n" + "=" * 60)
    print("DATABASE ORM TESTING")
    print("=" * 60)

    predictor = FraudPredictor()

    raw_data = pd.read_csv(
        DATA_DIR / "test.csv"
    )

    saved_predictions = pd.read_csv(
        REPORT_DIR / "test_predictions.csv"
    )

    # Confirm row alignment

    np.testing.assert_array_equal(
        raw_data["id"].to_numpy(),
        saved_predictions["id"].to_numpy()
    )

    fraud_positions = np.flatnonzero(
        saved_predictions["is_fraud"].to_numpy() == 1
    )

    assert len(fraud_positions) > 0

    position = int(fraud_positions[0])

    sample = raw_data.iloc[position][INPUT_FEATURES]

    features = json.loads(
        sample.to_json(double_precision=15)
    )

    # Validate using the existing API schema

    features = TransactionInput(
        **features
    ).model_dump()

    result = predictor.predict_single(features)

    assert result["is_fraud"] == 1

    request_id = uuid.uuid4()

    try:

        with SessionLocal() as db:

            # TEST 1: Insert transaction

            transaction = Transaction(
                request_id=request_id,

                amount_usd=Decimal(
                    str(features["amount_usd"])
                ),

                merchant_category=features[
                    "merchant_category"
                ],

                channel=features["channel"],

                transaction_features=features
            )

            db.add(transaction)
            db.flush()

            assert transaction.id is not None

            print("PASS: Transaction insertion")

            # TEST 2: Insert prediction

            prediction = Prediction(
                transaction_id=transaction.id,

                fraud_probability=result[
                    "fraud_probability"
                ],

                is_fraud=result["is_fraud"],

                prediction=result["prediction"],

                threshold=result["threshold"],

                model_name=result["model"],

                model_version=result["model_version"]
            )

            db.add(prediction)
            db.flush()

            assert prediction.id is not None

            print("PASS: Prediction insertion")

            # TEST 3: Insert fraud alert

            alert = FraudAlert(
                prediction_id=prediction.id,
                status="OPEN"
            )

            db.add(alert)
            db.flush()

            assert alert.id is not None

            print("PASS: Fraud alert insertion")

            # TEST 4: ORM relationships

            assert prediction.transaction.id == transaction.id

            assert len(transaction.predictions) == 1

            assert prediction.fraud_alert.id == alert.id

            print("PASS: ORM relationships")

            # TEST 5: Retrieve transaction

            statement = select(Transaction).where(
                Transaction.request_id == request_id
            )

            retrieved = db.execute(
                statement
            ).scalar_one()

            assert retrieved.id == transaction.id

            print("PASS: Transaction retrieval")

            # TEST 6: Update alert status

            alert.status = "CONFIRMED"

            alert.reviewed_at = datetime.now(
                timezone.utc
            )

            db.flush()

            db.refresh(alert)

            assert alert.status == "CONFIRMED"
            assert alert.reviewed_at is not None

            print("PASS: Fraud alert update")

            # TEST 7: Duplicate alert constraint

            try:

                with db.begin_nested():

                    duplicate_alert = FraudAlert(
                        prediction_id=prediction.id,
                        status="OPEN"
                    )

                    db.add(duplicate_alert)
                    db.flush()

            except IntegrityError:

                print("PASS: Duplicate alert rejected")

            else:

                raise AssertionError(
                    "Duplicate alert was accepted"
                )

            # TEST 8: Invalid score constraint

            try:

                with db.begin_nested():

                    prediction.fraud_probability = 1.5

                    db.flush()

            except IntegrityError:

                print("PASS: Invalid fraud score rejected")

            else:

                raise AssertionError(
                    "Invalid fraud score was accepted"
                )

            # Roll back demonstration records

            db.rollback()

        # TEST 9: Confirm rollback

        with SessionLocal() as db:

            statement = select(Transaction).where(
                Transaction.request_id == request_id
            )

            remaining = db.execute(
                statement
            ).scalar_one_or_none()

            assert remaining is None

            print("PASS: Database rollback")

        print("\n" + "=" * 60)
        print("ALL 9 DATABASE ORM TESTS PASSED")
        print("=" * 60)

    finally:

        engine.dispose()


if __name__ == "__main__":
    main()
