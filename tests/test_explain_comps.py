import numpy as np
import pandas as pd
import pytest

from avm.comps import CompsFinder
from avm.explain import GROUPS, local_contributions, reference_row
from avm.features import RAW_COLUMNS


def test_reference_row_is_typical(listings):
    ref = reference_row(listings[RAW_COLUMNS])
    assert list(ref.columns) == RAW_COLUMNS
    assert ref["neighborhood"].iloc[0] == listings["neighborhood"].mode().iloc[0]
    assert ref["size_m2"].iloc[0] == pytest.approx(listings["size_m2"].median())
    assert isinstance(ref["bedrooms"].iloc[0], (int, np.integer))


def test_local_contributions_reconcile(bundle, listings):
    x = listings.iloc[[5]]
    lc = local_contributions(bundle.point, x, bundle.reference)
    total = sum(lc["contributions"].values()) + lc["interaction_remainder"]
    assert total == pytest.approx(lc["prediction"] - lc["reference_prediction"], rel=1e-9, abs=1e-6)
    assert set(lc["contributions"]) == set(GROUPS)
    assert lc["prediction"] == pytest.approx(float(bundle.point.predict(x[RAW_COLUMNS])[0]))


def test_reference_home_has_zero_contributions(bundle):
    lc = local_contributions(bundle.point, bundle.reference, bundle.reference)
    assert all(abs(v) < 1e-6 for v in lc["contributions"].values())


def test_contributions_sorted_by_magnitude(bundle, listings):
    lc = local_contributions(bundle.point, listings.iloc[[11]], bundle.reference)
    mags = [abs(v) for v in lc["contributions"].values()]
    assert mags == sorted(mags, reverse=True)


def test_bigger_home_gets_positive_size_effect(bundle):
    x = bundle.reference.copy()
    x["size_m2"] = x["size_m2"] * 2
    lc = local_contributions(bundle.point, x, bundle.reference)
    assert lc["contributions"]["size_m2"] > 0


def test_global_importance_ranks_size_high(bundle):
    names = [r["feature"] for r in bundle.importance]
    assert set(names) == set(RAW_COLUMNS)
    assert "size_m2" in names[:2]
    vals = [r["mae_increase"] for r in bundle.importance]
    assert vals == sorted(vals, reverse=True)


def test_comps_returns_k_same_type(listings):
    cf = CompsFinder.fit(listings)
    subj = listings.iloc[[3]]
    c = cf.find(subj, k=6)
    assert len(c) == 6
    assert (c["property_type"] == subj["property_type"].iloc[0]).all()
    assert c["similarity_distance"].is_monotonic_increasing


def test_comps_exact_match_first(listings):
    cf = CompsFinder.fit(listings)
    subj = listings.iloc[[42]]
    c = cf.find(subj, k=3)
    assert c["listing_id"].iloc[0] == subj["listing_id"].iloc[0]
    assert c["distance_km"].iloc[0] == pytest.approx(0.0, abs=1e-6)


def test_comps_are_local(listings):
    cf = CompsFinder.fit(listings)
    c = cf.find(listings.iloc[[10]], k=5)
    rnd = listings.sample(5, random_state=0)
    from avm.data import haversine_km
    s = listings.iloc[10]
    rnd_km = haversine_km(rnd["lat"], rnd["lon"], s["lat"], s["lon"]).mean()
    assert c["distance_km"].mean() < rnd_km


def test_comps_value_within_range(listings):
    cf = CompsFinder.fit(listings)
    c = cf.find(listings.iloc[[20]], k=5)
    v = CompsFinder.comps_value(c)
    assert c["size_adjusted_value"].min() <= v <= c["size_adjusted_value"].max()
    assert np.allclose(c["price_per_m2"], c["price"] / c["size_m2"])


def test_comps_invalid_k(listings):
    with pytest.raises(ValueError):
        CompsFinder.fit(listings).find(listings.iloc[[0]], k=0)
