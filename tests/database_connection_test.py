from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from database.connection import engine


def main():

    print("\n" + "=" * 60)
    print("POSTGRESQL CONNECTION TEST")
    print("=" * 60)

    try:

        with engine.connect() as connection:

            result = connection.execute(
                text("SELECT 1")
            ).scalar_one()

            assert result == 1

            print("PASS: Database connection")

            database_name = connection.execute(
                text("SELECT current_database()")
            ).scalar_one()

            assert database_name == "fraud_detection"

            print("PASS: Database name")

            username = connection.execute(
                text("SELECT current_user")
            ).scalar_one()

            assert username == "fraud_user"

            print("PASS: Database user")

            version = connection.execute(
                text("SELECT version()")
            ).scalar_one()

            print("\nDATABASE INFORMATION")
            print("=" * 60)

            print(f"Database: {database_name}")
            print(f"User: {username}")
            print(f"Version: {version}")

        print("\nALL DATABASE CONNECTION TESTS PASSED")

    except SQLAlchemyError as exc:

        print(
            f"Database connection failed: "
            f"{type(exc).__name__}"
        )

        raise SystemExit(1) from None

    finally:

        engine.dispose()


if __name__ == "__main__":
    main()
