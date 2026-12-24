"""Seeded synthetic housing dataset generator.

The data imitates the structure of a mid-sized fictional city ("Harborview"):
neighborhoods with different price levels, a city centre, property size, rooms,
age, condition and coordinates. No real data or real places are used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CITY_CENTER = (45.000, 10.000)  # fictional lat/lon of the city centre

# name: (centre lat offset, centre lon offset, base price per m2, spread km)
NEIGHBORHOODS: dict[str, tuple[float, float, float, float]] = {
    "Old Harbor":    (0.004, 0.006, 5200.0, 1.2),
    "Lantern Hill":  (0.030, -0.020, 4600.0, 1.8),
    "Riverside":     (-0.025, 0.030, 3900.0, 2.0),
    "Mill District": (-0.040, -0.035, 3100.0, 2.2),
    "Cedar Park":    (0.055, 0.045, 3500.0, 2.5),
    "Northgate":     (0.080, -0.010, 2700.0, 3.0),
    "Bayview":       (-0.070, 0.070, 4200.0, 2.0),
    "Ironworks":     (-0.085, -0.080, 2300.0, 3.0),
}
CONDITIONS = ["poor", "fair", "good", "very_good", "excellent"]
CONDITION_EFFECT = {"poor": -0.18, "fair": -0.08, "good": 0.0, "very_good": 0.07, "excellent": 0.14}
PROPERTY_TYPES = ["apartment", "townhouse", "detached"]
KM_PER_DEG_LAT = 111.0


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km (vectorised)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def generate_listings(n: int = 4000, seed: int = 42, ref_year: int = 2026) -> pd.DataFrame:
    """Generate ``n`` synthetic sold listings with a known price-generating process."""
    rng = np.random.default_rng(seed)
    names = list(NEIGHBORHOODS)
    weights = np.array([0.10, 0.12, 0.15, 0.14, 0.14, 0.13, 0.10, 0.12])
    nb = rng.choice(names, size=n, p=weights / weights.sum())

    lat = np.empty(n)
    lon = np.empty(n)
    for name in names:
        m = nb == name
        dlat, dlon, _, spread = NEIGHBORHOODS[name]
        sd_deg = spread / KM_PER_DEG_LAT / 2
        lat[m] = CITY_CENTER[0] + dlat + rng.normal(0, sd_deg, m.sum())
        lon[m] = CITY_CENTER[1] + dlon + rng.normal(0, sd_deg / np.cos(np.radians(45)), m.sum())

    ptype = rng.choice(PROPERTY_TYPES, size=n, p=[0.40, 0.25, 0.35])
    size_mu = np.select([ptype == "apartment", ptype == "townhouse"], [np.log(75), np.log(120)], np.log(165))
    size = np.clip(np.exp(rng.normal(size_mu, 0.28)), 28, 600).round(0)
    bedrooms = np.clip(np.round(size / 35 + rng.normal(0, 0.7, n)), 1, 8).astype(int)
    bathrooms = np.clip(np.round(bedrooms * 0.55 + rng.normal(0.3, 0.5, n)), 1, 5).astype(int)
    year_built = np.clip(np.round(rng.normal(1985, 25, n)), 1900, ref_year).astype(int)
    age = ref_year - year_built
    # newer homes are more likely to be in better condition
    cond_score = np.clip(np.round(2.6 - age / 45 + rng.normal(0, 0.9, n)), 0, 4).astype(int)
    condition = np.array(CONDITIONS)[cond_score]
    garage = (rng.random(n) < np.where(ptype == "apartment", 0.25, 0.75)).astype(int)
    lot_size = np.where(ptype == "apartment", 0.0, np.clip(rng.lognormal(np.log(350), 0.5, n), 80, 3000)).round(0)

    dist = haversine_km(lat, lon, CITY_CENTER[0], CITY_CENTER[1])
    base = np.array([NEIGHBORHOODS[x][2] for x in nb])
    type_eff = np.select([ptype == "apartment", ptype == "townhouse"], [0.0, 0.03], 0.06)
    age_eff = np.where(age <= 5, 0.08, 0.0) - 0.0035 * np.minimum(age, 70) + np.where(age > 90, 0.10, 0.0)
    cond_eff = np.array([CONDITION_EFFECT[c] for c in condition])
    # non-linear structure a linear model cannot capture fully:
    # - condition matters more for old homes (renovation value)
    # - size elasticity flattens for large apartments
    # - a smooth "waterfront" premium along the southern coastline
    # - a small park/amenity hotspot north-east of the centre
    # - lot size only adds value to non-apartments, with diminishing returns
    cond_eff = cond_eff * (1.0 + np.minimum(age, 80) / 80)
    log_size = np.log(size)
    size_eff = np.where((ptype == "apartment") & (size > 110), 0.93 * np.log(110) + 0.55 * (log_size - np.log(110)), 0.93 * log_size)
    coast_km = np.maximum(0.0, (lat - (CITY_CENTER[0] - 0.095)) * KM_PER_DEG_LAT)
    water_eff = 0.22 * np.exp(-coast_km / 1.5)
    park_km = haversine_km(lat, lon, CITY_CENTER[0] + 0.05, CITY_CENTER[1] + 0.04)
    park_eff = 0.10 * np.exp(-(park_km / 1.2) ** 2)
    lot_eff = np.where(ptype == "apartment", 0.0, 0.09 * np.log1p(lot_size / 150))
    log_price = (
        np.log(base)
        + size_eff
        + cond_eff
        + age_eff
        + type_eff
        - 0.12 * np.sqrt(dist)
        + water_eff
        + park_eff
        + 0.03 * (bathrooms - 1)
        + 0.04 * garage
        + lot_eff
        + rng.normal(0, 0.10, n)
    )
    price = np.round(np.exp(log_price), -2)

    sale_month = rng.integers(1, 13, n)
    return pd.DataFrame({
        "listing_id": [f"HV-{i:05d}" for i in range(n)],
        "neighborhood": nb,
        "property_type": ptype,
        "size_m2": size,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "year_built": year_built,
        "condition": condition,
        "garage": garage,
        "lot_size_m2": lot_size,
        "lat": lat.round(6),
        "lon": lon.round(6),
        "sale_month": sale_month,
        "price": price,
    })
