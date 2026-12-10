from sqlalchemy import select, func

from database.models import (
    Prediction,
    Transaction
)


def get_explanation_sample(
    db,
    predictor,
    sample_size=100
):

    conditions = (

        Prediction.model_version
        == predictor.model_version,

        Prediction.model_name
        == predictor.model_name,

        func.abs(
            Prediction.threshold
            - predictor.threshold
        ) <= 1e-12
    )

    query = (

        select(

            Transaction.transaction_features,

            Prediction.fraud_probability,

            Prediction.is_fraud
        )

        .select_from(Prediction)

        .join(
            Transaction,
            Prediction.transaction_id == Transaction.id
        )

        .where(*conditions)

        .order_by(Prediction.id.desc())

        .limit(sample_size)
    )

    rows = db.execute(query).all()

    transactions = []

    scores = []

    labels = []

    for row in rows:

        transactions.append(
            row.transaction_features
        )

        scores.append(
            row.fraud_probability
        )

        labels.append(
            row.is_fraud
        )

    return transactions, scores, labels
