import csv
import io

import pandas as pd

from pydantic import ValidationError

from api.schemas import TransactionInput

from src.config import INPUT_FEATURES

from dashboard.config import (
    MAX_UPLOAD_ROWS,
    MAX_UPLOAD_MB
)


class CSVValidationError(ValueError):
    pass


def load_csv(uploaded_file):

    # Check file size

    if uploaded_file.size > MAX_UPLOAD_MB * 1024 * 1024:

        raise CSVValidationError(
            f"File exceeds {MAX_UPLOAD_MB} MB."
        )

    content = uploaded_file.getvalue()

    # Check the original CSV header for duplicates

    try:

        decoded = content.decode("utf-8-sig")

        reader = csv.reader(
            io.StringIO(decoded)
        )

        header = next(reader)

    except (UnicodeDecodeError, StopIteration):

        raise CSVValidationError(
            "CSV is empty or is not UTF-8 encoded."
        ) from None

    if len(header) != len(set(header)):

        raise CSVValidationError(
            "Duplicate column names detected."
        )

    # Read CSV while preserving source IDs

    try:

        df = pd.read_csv(
            io.BytesIO(content),
            dtype={"id": "string"},
            nrows=MAX_UPLOAD_ROWS + 1
        )

    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError
    ):

        raise CSVValidationError(
            "Unable to read the CSV file."
        ) from None

    if df.empty:

        raise CSVValidationError(
            "The uploaded CSV contains no transactions."
        )

    if len(df) > MAX_UPLOAD_ROWS:

        raise CSVValidationError(
            f"Maximum {MAX_UPLOAD_ROWS:,} "
            "transactions allowed."
        )

    return df


def validate_dataset(df):

    required_columns = list(INPUT_FEATURES)

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    extra_columns = [
        column
        for column in df.columns
        if column not in required_columns
        and column != "id"
    ]

    if missing_columns:

        raise CSVValidationError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    missing_values = df[
        required_columns
    ].isna().sum()

    missing_values = missing_values[
        missing_values > 0
    ]

    if not missing_values.empty:

        details = ", ".join(
            f"{column}: {count}"
            for column, count
            in missing_values.items()
        )

        raise CSVValidationError(
            "Missing values detected: " + details
        )

    # Validate each transaction using the API schema

    records = df[
        required_columns
    ].to_dict(orient="records")

    validated_records = []

    errors = []

    invalid_rows = 0

    for index, record in enumerate(records):

        try:

            transaction = (
                TransactionInput.model_validate(
                    record
                )
            )

            validated_records.append(
                transaction.model_dump(mode="json")
            )

        except ValidationError as exc:

            invalid_rows += 1

            for error in exc.errors():

                if len(errors) >= 20:
                    break

                errors.append({
                    "row": index + 1,

                    "field": ".".join(
                        str(part)
                        for part in error["loc"]
                    ),

                    "error": error["msg"]
                })

    return {
        "valid": invalid_rows == 0,

        "records": validated_records,

        "errors": errors,

        "invalid_rows": invalid_rows,

        "extra_columns": extra_columns,

        "total_rows": len(df)
    }
