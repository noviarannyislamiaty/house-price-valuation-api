"""FastAPI service exposing the AVM: /health, /valuate, /comps."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import __version__
from .comps import CompsFinder
from .data import CONDITIONS, NEIGHBORHOODS, PROPERTY_TYPES
from .explain import local_contributions
from .features import RAW_COLUMNS
from .model import AVMBundle

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "avm_bundle.joblib"

Neighborhood = Literal[tuple(NEIGHBORHOODS)]  # type: ignore[valid-type]
PropertyType = Literal[tuple(PROPERTY_TYPES)]  # type: ignore[valid-type]
Condition = Literal[tuple(CONDITIONS)]  # type: ignore[valid-type]


class Property(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "neighborhood": "Riverside", "property_type": "townhouse", "size_m2": 120, "bedrooms": 3,
        "bathrooms": 2, "year_built": 2004, "condition": "good", "garage": 1, "lot_size_m2": 220,
        "lat": 44.978, "lon": 10.031}})

    neighborhood: Neighborhood
    property_type: PropertyType
    size_m2: float = Field(gt=15, le=1000)
    bedrooms: int = Field(ge=1, le=10)
    bathrooms: int = Field(ge=1, le=8)
    year_built: int = Field(ge=1850, le=2026)
    condition: Condition
    garage: int = Field(ge=0, le=1)
    lot_size_m2: float = Field(ge=0, le=10000)
    lat: float = Field(ge=44.80, le=45.20)
    lon: float = Field(ge=9.75, le=10.25)

    @model_validator(mode="after")
    def _consistency(self):
        if self.bathrooms > self.bedrooms + 2:
            raise ValueError("bathrooms cannot exceed bedrooms + 2")
        if self.size_m2 / self.bedrooms < 10:
            raise ValueError("less than 10 m2 per bedroom is not plausible")
        return self

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame([self.model_dump()])[RAW_COLUMNS]


class ValuationRequest(BaseModel):
    property: Property
    explain: bool = True


class CompsRequest(BaseModel):
    property: Property
    k: int = Field(default=5, ge=1, le=20)
    same_type: bool = True


class Driver(BaseModel):
    feature: str
    effect: float


class ValuationResponse(BaseModel):
    estimate: float
    lower: float
    upper: float
    interval_level: float
    price_per_m2: float
    currency: str = "USD"
    drivers: list[Driver] | None = None
    reference_estimate: float | None = None
    interaction_remainder: float | None = None
    model_version: str


class Comp(BaseModel):
    listing_id: str
    neighborhood: str
    property_type: str
    size_m2: float
    bedrooms: int
    year_built: int
    condition: str
    price: float
    price_per_m2: float
    distance_km: float
    size_adjusted_value: float


class CompsResponse(BaseModel):
    comps: list[Comp]
    comps_value: float


def create_app(bundle: AVMBundle | None = None, model_path: str | Path | None = None) -> FastAPI:
    app = FastAPI(title="Harborview Homes Realty (fictional) - AVM API", version=__version__)
    state: dict[str, AVMBundle | None] = {"bundle": bundle}

    def get_bundle() -> AVMBundle:
        if state["bundle"] is None:
            path = Path(model_path or os.environ.get("AVM_MODEL_PATH", DEFAULT_MODEL))
            if not path.exists():
                raise HTTPException(503, f"model not found at {path}; run scripts/train.py")
            state["bundle"] = AVMBundle.load(path)
        return state["bundle"]  # type: ignore[return-value]

    @app.get("/health")
    def health():
        try:
            b = get_bundle()
        except HTTPException as e:
            return {"status": "degraded", "model_loaded": False, "detail": e.detail}
        g = b.metrics.get("holdout_gbm", {})
        return {"status": "ok", "model_loaded": True, "model_version": b.version,
                "trained_rows": b.metrics.get("n_rows"), "holdout_mape": g.get("MAPE"),
                "interval_level": b.interval_level}

    @app.post("/valuate", response_model=ValuationResponse)
    def valuate(req: ValuationRequest):
        b = get_bundle()
        x = req.property.frame()
        r = b.predict(x).iloc[0]
        out = ValuationResponse(
            estimate=round(float(r.estimate), 0), lower=round(float(r.lower), 0),
            upper=round(float(r.upper), 0), interval_level=b.interval_level,
            price_per_m2=round(float(r.estimate) / req.property.size_m2, 2), model_version=b.version)
        if req.explain:
            lc = local_contributions(b.point, x, b.reference)
            out.drivers = [Driver(feature=k, effect=round(v, 0)) for k, v in lc["contributions"].items()]
            out.reference_estimate = round(lc["reference_prediction"], 0)
            out.interaction_remainder = round(lc["interaction_remainder"], 0)
        return out

    @app.post("/comps", response_model=CompsResponse)
    def comps(req: CompsRequest):
        b = get_bundle()
        c = b.comps.find(req.property.frame(), k=req.k, same_type=req.same_type)
        rows = [Comp(**{k: rec[k] for k in Comp.model_fields}) for rec in c.to_dict("records")]
        return CompsResponse(comps=rows, comps_value=round(CompsFinder.comps_value(c), 0))

    return app


app = create_app()
