import numpy as np
import pandas as pd
import pytest

from avm.data import CITY_CENTER, CONDITIONS, NEIGHBORHOODS, PROPERTY_TYPES, generate_listings, haversine_km
from avm.features import FEATURES, RAW_COLUMNS, engineer


def test_generator_is_deterministic():
    a = generate_listings(200, seed=1)
    b = generate_listings(200, seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_different_seeds_differ():
    assert not generate_listings(200, seed=1)["price"].equals(generate_listings(200, seed=2)["price"])


def test_schema_and_value_ranges(listings):
    assert len(listings) == 900
    assert set(RAW_COLUMNS + ["price", "listing_id"]).issubset(listings.columns)
    assert listings["listing_id"].is_unique
    assert set(listings["neighborhood"]).issubset(NEIGHBORHOODS)
    assert set(listings["property_type"]).issubset(PROPERTY_TYPES)
    assert set(listings["condition"]).issubset(CONDITIONS)
    assert (listings["price"] > 0).all()
    assert listings["size_m2"].between(28, 600).all()
    assert (listings.loc[listings["property_type"] == "apartment", "lot_size_m2"] == 0).all()
    assert listings[RAW_COLUMNS].notna().all().all()


def test_price_has_realistic_structure(listings):
    # bigger homes cost more; more central neighbourhood is pricier per m2
    assert np.corrcoef(np.log(listings["size_m2"]), np.log(listings["price"]))[0, 1] > 0.6
    ppm = (listings["price"] / listings["size_m2"]).groupby(listings["neighborhood"]).median()
    assert ppm["Old Harbor"] > ppm["Ironworks"] * 1.5
    by_cond = (listings["price"] / listings["size_m2"]).groupby(listings["condition"]).median()
    assert by_cond["excellent"] > by_cond["poor"]


def test_haversine_known_distance():
    # one degree of latitude ~ 111.2 km
    assert haversine_km(0.0, 0.0, 1.0, 0.0) == pytest.approx(111.19, abs=0.1)
    assert haversine_km(*CITY_CENTER, *CITY_CENTER) == pytest.approx(0.0)


def test_engineer_outputs_expected_features(listings):
    f = engineer(listings)
    assert list(f.columns) == FEATURES
    assert len(f) == len(listings)
    assert np.allclose(f["log_size"], np.log(listings["size_m2"]))
    assert (f["age"] >= 0).all()
    assert set(f["is_new"].unique()).issubset({0.0, 1.0})
    assert f.select_dtypes("number").notna().all().all()


def test_engineer_distance_zero_at_center(listings):
    row = listings.iloc[[0]].copy()
    row["lat"], row["lon"] = CITY_CENTER
    assert engineer(row)["dist_center_km"].iloc[0] == pytest.approx(0.0, abs=1e-9)


def test_engineer_missing_column_raises(listings):
    with pytest.raises(ValueError, match="missing columns"):
        engineer(listings.drop(columns=["lat"]))


def test_engineer_unknown_condition_raises(listings):
    bad = listings.iloc[:3].copy()
    bad["condition"] = "ruined"
    with pytest.raises(ValueError, match="condition"):
        engineer(bad)
