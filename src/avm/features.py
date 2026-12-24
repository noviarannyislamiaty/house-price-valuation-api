"""Feature engineering shared by training, inference and the API."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import CITY_CENTER, CONDITIONS, haversine_km

RAW_COLUMNS = [
    "neighborhood", "property_type", "size_m2", "bedrooms", "bathrooms", "year_built",
    "condition", "garage", "lot_size_m2", "lat", "lon",
]
CATEGORICAL = ["neighborhood", "property_type"]
NUMERIC = [
    "size_m2", "log_size", "bedrooms", "bathrooms", "age", "is_new", "condition_score",
    "garage", "log_lot", "dist_center_km", "m2_per_bedroom", "bath_per_bed", "lat", "lon",
]
FEATURES = CATEGORICAL + NUMERIC


def engineer(df: pd.DataFrame, ref_year: int = 2026) -> pd.DataFrame:
    """Return a frame with model features derived from raw listing columns."""
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    out = pd.DataFrame(index=df.index)
    out["neighborhood"] = df["neighborhood"].astype(str)
    out["property_type"] = df["property_type"].astype(str)
    out["size_m2"] = df["size_m2"].astype(float)
    out["log_size"] = np.log(out["size_m2"])
    out["bedrooms"] = df["bedrooms"].astype(float)
    out["bathrooms"] = df["bathrooms"].astype(float)
    out["age"] = (ref_year - df["year_built"].astype(float)).clip(lower=0)
    out["is_new"] = (out["age"] <= 5).astype(float)
    cmap = {c: i for i, c in enumerate(CONDITIONS)}
    out["condition_score"] = df["condition"].map(cmap).astype(float)
    out["garage"] = df["garage"].astype(float)
    out["log_lot"] = np.log1p(df["lot_size_m2"].astype(float))
    out["dist_center_km"] = haversine_km(df["lat"].astype(float), df["lon"].astype(float), *CITY_CENTER)
    out["m2_per_bedroom"] = out["size_m2"] / out["bedrooms"].clip(lower=1)
    out["bath_per_bed"] = out["bathrooms"] / out["bedrooms"].clip(lower=1)
    out["lat"] = df["lat"].astype(float)
    out["lon"] = df["lon"].astype(float)
    if out["condition_score"].isna().any():
        raise ValueError("unknown condition value")
    return out[FEATURES]
