from sqlalchemy import inspect

from database.connection import Base, engine
import database.models


def main():

    print("\n" + "=" * 60)
    print("DATABASE INITIALIZATION")
    print("=" * 60)

    try:

        Base.metadata.create_all(bind=engine)

        print("PASS: Database schema initialized")

        inspector = inspect(engine)

        tables = inspector.get_table_names(
            schema="public"
        )

        expected_tables = {
            "transactions",
            "predictions",
            "fraud_alerts"
        }

        assert expected_tables.issubset(set(tables))

        print("\nAVAILABLE TABLES")
        print("=" * 60)

        for table in sorted(expected_tables):

            columns = inspector.get_columns(
                table,
                schema="public"
            )

            print(
                f"{table}: {len(columns)} columns"
            )

        print("\nALL DATABASE TABLES CREATED SUCCESSFULLY")

    finally:

        engine.dispose()


if __name__ == "__main__":
    main()
