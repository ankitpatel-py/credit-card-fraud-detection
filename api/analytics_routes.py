from typing import Annotated

from fastapi import APIRouter, Depends

from sqlalchemy.orm import Session

from database.connection import get_db

from database.analytics_repository import (
    get_grouped_risk,
    get_financial_exposure,
    get_temporal_risk,
    get_risk_segments
)


router = APIRouter(
    prefix="/analytics",
    tags=["Advanced Risk Analytics"]
)

DatabaseSession = Annotated[
    Session,
    Depends(get_db)
]


@router.get("/merchant-risk")
def merchant_risk(db: DatabaseSession):

    return get_grouped_risk(
        db,
        group_by="merchant"
    )


@router.get("/channel-risk")
def channel_risk(db: DatabaseSession):

    return get_grouped_risk(
        db,
        group_by="channel"
    )


@router.get("/financial-exposure")
def financial_exposure(db: DatabaseSession):

    return get_financial_exposure(db)


@router.get("/temporal-risk")
def temporal_risk(db: DatabaseSession):

    return get_temporal_risk(db)


@router.get("/risk-segments")
def risk_segments(db: DatabaseSession):

    return get_risk_segments(db)
