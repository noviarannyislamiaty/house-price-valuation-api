import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from avm.features import RAW_COLUMNS
from avm.model import (AVMBundle, PricePerM2Regressor, conformal_adjustment, cross_validate,
                       interval_coverage, make_baseline, make_gbm, regression_metrics)


def test_regression_metrics_known_values():
    m = regression_metrics([100, 200], [110, 180])
    assert m["MAE"] == pytest.approx(15)
    assert m["MAPE"] == pytest.approx(10.0)
    assert m["R2"] == pytest.approx(1 - (100 + 400) / 5000)


def test_perfect_prediction_metrics():
    m = regression_metrics([1, 2, 3], [1, 2, 3])
    assert m["MAE"] == 0 and m["R2"] == 1


def test_interval_coverage():
    c = interval_coverage([10, 20, 30, 40], [5, 25, 25, 35], [15, 30, 35, 45])
    assert c["coverage"] == pytest.approx(0.75)


def test_conformal_adjustment_reaches_level():
    rng = np.random.default_rng(0)
    y = np.exp(rng.normal(12, 0.3, 500))
    lo, hi = y * np.exp(rng.normal(-0.05, 0.1, 500)), y * np.exp(rng.normal(0.05, 0.1, 500))
    q = conformal_adjustment(y, lo, hi, 0.9)
    cov = interval_coverage(y, lo * np.exp(-q), hi * np.exp(q))["coverage"]
    assert cov >= 0.9


def test_conformal_negative_when_intervals_too_wide():
    y = np.full(100, 100.0)
    assert conformal_adjustment(y, y * 0.5, y * 2.0, 0.8) < 0


def test_price_per_m2_wrapper_recovers_linear_relation():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"size_m2": rng.uniform(50, 200, 300)})
    y = 3000 * X["size_m2"]  # constant price per m2
    m = PricePerM2Regressor(LinearRegression()).fit(X, y)
    assert np.allclose(m.predict(X), y, rtol=1e-6)


def test_cross_validate_structure(listings):
    X, y = listings[RAW_COLUMNS], listings["price"]
    r = cross_validate(make_baseline, X, y, n_splits=3)
    assert len(r["folds"]) == 3
    assert set(r["mean"]) == {"MAE", "MAPE", "MedAPE", "R2"}
    assert r["mean"]["R2"] > 0.85


def test_gbm_beats_naive_mean(listings):
    X, y = listings[RAW_COLUMNS], listings["price"]
    tr, te = slice(0, 700), slice(700, None)
    m = make_gbm().fit(X.iloc[tr], y.iloc[tr])
    gbm_mae = regression_metrics(y.iloc[te], m.predict(X.iloc[te]))["MAE"]
    naive_mae = float(np.mean(np.abs(y.iloc[te] - y.iloc[tr].mean())))
    assert gbm_mae < 0.4 * naive_mae


def test_bundle_metrics_present_and_sane(bundle):
    m = bundle.metrics
    for k in ("holdout_baseline", "holdout_gbm", "holdout_interval", "holdout_interval_raw"):
        assert k in m
    assert m["holdout_gbm"]["R2"] > 0.85
    assert m["holdout_gbm"]["MAPE"] < 20
    assert 0.6 < m["holdout_interval"]["coverage"] <= 1.0


def test_bundle_interval_ordering(bundle, listings):
    p = bundle.predict(listings.head(50))
    assert (p["lower"] <= p["estimate"]).all()
    assert (p["estimate"] <= p["upper"]).all()
    assert (p["lower"] > 0).all()


def test_bundle_save_load_roundtrip(bundle, listings, tmp_path):
    path = bundle.save(tmp_path / "m" / "avm.joblib")
    loaded = AVMBundle.load(path)
    pd.testing.assert_frame_equal(bundle.predict(listings.head(20)), loaded.predict(listings.head(20)))


def test_load_rejects_wrong_object(tmp_path):
    import joblib
    p = tmp_path / "x.joblib"
    joblib.dump({"not": "a bundle"}, p)
    with pytest.raises(TypeError):
        AVMBundle.load(p)
