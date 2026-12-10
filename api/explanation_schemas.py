from typing import Literal
from pydantic import BaseModel


class FeatureContribution(BaseModel):

    feature: str
    transformed_feature: str
    transformed_value: float
    shap_value: float
    absolute_importance: float

    direction: Literal[
        "increases_score",
        "decreases_score",
        "neutral"
    ]


class ExplanationResponse(BaseModel):

    method: str
    output_space: str

    base_value: float
    raw_margin: float
    reconstructed_margin: float

    fraud_probability: float
    reconstructed_probability: float

    margin_error: float
    score_error: float

    threshold: float
    is_fraud: Literal[0, 1]
    prediction: str

    model: str
    model_version: str

    feature_count: int
    contributions: list[FeatureContribution]
