"""Comparable-sales ("comps") finder based on nearest neighbours."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from .data import CITY_CENTER, CONDITIONS, KM_PER_DEG_LAT, haversine_km

# how much each dimension matters when looking for comparables (after scaling)
WEIGHTS = {"y_km": 1.0, "x_km": 1.0, "log_size": 4.0, "bedrooms": 0.6, "age": 0.04, "condition": 0.5}


def _space(df: pd.DataFrame) -> np.ndarray:
    cmap = {c: i for i, c in enumerate(CONDITIONS)}
    lat = df["lat"].astype(float).to_numpy()
    lon = df["lon"].astype(float).to_numpy()
    cols = {
        "y_km": (lat - CITY_CENTER[0]) * KM_PER_DEG_LAT,
        "x_km": (lon - CITY_CENTER[1]) * KM_PER_DEG_LAT * np.cos(np.radians(CITY_CENTER[0])),
        "log_size": np.log(df["size_m2"].astype(float).to_numpy()),
        "bedrooms": df["bedrooms"].astype(float).to_numpy(),
        "age": 2026 - df["year_built"].astype(float).to_numpy(),
        "condition": df["condition"].map(cmap).astype(float).to_numpy(),
    }
    return np.column_stack([cols[k] * WEIGHTS[k] for k in WEIGHTS])


@dataclass
class CompsFinder:
    sales: pd.DataFrame
    nn: NearestNeighbors

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "CompsFinder":
        keep = ["listing_id", "neighborhood", "property_type", "size_m2", "bedrooms", "bathrooms",
                "year_built", "condition", "lat", "lon", "price"]
        sales = df[[c for c in keep if c in df.columns]].reset_index(drop=True).copy()
        nn = NearestNeighbors().fit(_space(sales))
        return cls(sales=sales, nn=nn)

    def find(self, subject: pd.DataFrame, k: int = 5, same_type: bool = True) -> pd.DataFrame:
        """Return the ``k`` most similar past sales with distance and a size-adjusted value."""
        if k < 1:
            raise ValueError("k must be >= 1")
        s = subject.iloc[[0]]
        pool = min(len(self.sales), max(k * 10, 50))
        dist, idx = self.nn.kneighbors(_space(s), n_neighbors=pool)
        cand = self.sales.iloc[idx[0]].copy()
        cand["similarity_distance"] = dist[0]
        if same_type and "property_type" in s:
            same = cand[cand["property_type"] == s["property_type"].iloc[0]]
            if len(same) >= k:
                cand = same
        cand = cand.head(k).copy()
        cand["distance_km"] = haversine_km(cand["lat"], cand["lon"], float(s["lat"].iloc[0]), float(s["lon"].iloc[0]))
        cand["price_per_m2"] = cand["price"] / cand["size_m2"]
        cand["size_adjusted_value"] = cand["price_per_m2"] * float(s["size_m2"].iloc[0])
        return cand.reset_index(drop=True)

    @staticmethod
    def comps_value(comps: pd.DataFrame) -> float:
        """Inverse-distance weighted size-adjusted value (a classic appraiser cross-check)."""
        w = 1.0 / (comps["similarity_distance"].to_numpy() + 0.05)
        return float(np.sum(w * comps["size_adjusted_value"].to_numpy()) / np.sum(w))
