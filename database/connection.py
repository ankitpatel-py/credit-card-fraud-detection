import os

from dotenv import load_dotenv

from sqlalchemy import create_engine, URL
from sqlalchemy.orm import (
    DeclarativeBase,
    sessionmaker
)

from src.config import BASE_DIR


load_dotenv(BASE_DIR / ".env")


DB_HOST = os.getenv("DB_HOST", "127.0.0.1")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME", "fraud_detection")
DB_USER = os.getenv("DB_USER", "fraud_user")
DB_PASSWORD = os.getenv("DB_PASSWORD")


if not DB_PASSWORD:
    raise RuntimeError(
        "DB_PASSWORD is missing from environment configuration."
    )


DATABASE_URL = URL.create(
    drivername="postgresql+psycopg",
    username=DB_USER,
    password=DB_PASSWORD,
    host=DB_HOST,
    port=DB_PORT,
    database=DB_NAME
)


engine = create_engine(
    DATABASE_URL,

    pool_size=5,

    max_overflow=10,

    pool_pre_ping=True,

    pool_timeout=10,

    connect_args={
        "connect_timeout": 5
    },

    echo=False
)


SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False
)


class Base(DeclarativeBase):
    pass


def get_db():

    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()
