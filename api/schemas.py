from typing import Literal
from pydantic import BaseModel, Field, ConfigDict


MerchantCategory = Literal[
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

CardType = Literal[
    "Mastercard",
    "Visa",
    "Amex",
    "RuPay",
    "Discover"
]

AuthMethod = Literal[
    "OTP",
    "PIN",
    "3D Secure",
    "Biometric",
    "No Authentication"
]

Channel = Literal[
    "POS",
    "In-App",
    "Online",
    "ATM",
    "Contactless"
]

DeviceType = Literal[
    "iPhone",
    "Android Phone",
    "Tablet",
    "Windows PC",
    "POS Terminal",
    "Mac",
    "ATM Machine",
    "Smart Watch"
]


class TransactionInput(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    # Financial features
    amount_usd: float = Field(ge=0)
    account_balance_usd: float = Field(gt=0)

    # Transaction behaviour
    hours_since_last_txn: float = Field(ge=0)
    txn_count_last_24h: int = Field(ge=0)
    distance_from_home_km: float = Field(ge=0)

    # Customer information
    card_age_months: int = Field(ge=0)
    customer_age: int = Field(ge=0)

    # Risk features
    cvv_retry_count: int = Field(ge=0)
    velocity_score: float = Field(ge=0)
    merchant_risk_score: float = Field(ge=0, le=100)
    prior_disputes: int = Field(ge=0)

    # Temporal features
    time_of_day_hour: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)

    # Categorical features
    merchant_category: MerchantCategory
    card_type: CardType
    auth_method: AuthMethod
    channel: Channel
    device_type: DeviceType

    # Binary features
    is_foreign_transaction: Literal[0, 1]
    is_new_merchant: Literal[0, 1]
    used_vpn: Literal[0, 1]
    ip_country_mismatch: Literal[0, 1]
    billing_shipping_mismatch: Literal[0, 1]


class PredictionResponse(BaseModel):

    fraud_probability: float = Field(ge=0, le=1)
    is_fraud: Literal[0, 1]
    prediction: Literal["Legitimate", "Fraud Alert"]
    threshold: float
    model: str
    model_version: str


class BatchTransactionInput(BaseModel):

    model_config = ConfigDict(extra="forbid")

    transactions: list[TransactionInput] = Field(
        min_length=1,
        max_length=1000
    )


class BatchPredictionResponse(BaseModel):

    total_transactions: int
    legitimate_count: int
    fraud_alert_count: int
    predictions: list[PredictionResponse]
