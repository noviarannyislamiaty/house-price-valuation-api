"""Model building, cross-validation, quantile intervals and the saved bundle."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from .comps import CompsFinder
from .explain import global_importance, reference_row
from .features import CATEGORICAL, NUMERIC, RAW_COLUMNS, engineer

TARGET = "price"


def _log_target(reg) -> TransformedTargetRegressor:
    return TransformedTargetRegressor(regressor=reg, func=np.log, inverse_func=np.exp)


def make_baseline() -> Pipeline:
    """Linear baseline: one-hot categoricals + scaled numerics + Ridge on log(price)."""
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ])
    return Pipeline([
        ("features", FunctionTransformer(engineer)),
        ("pre", pre),
        ("model", _log_target(Ridge(alpha=1.0))),
    ])


class PricePerM2Regressor(BaseEstimator, RegressorMixin):
    """Fit ``estimator`` on log(price / size_m2) and convert back to a price.

    Valuers think in price per square metre; letting the trees model that
    instead of the raw price removes the dominant (smooth) size effect, which
    tree ensembles otherwise approximate with coarse steps.
    """

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        size = X["size_m2"].astype(float).to_numpy()
        self.estimator_ = clone(self.estimator).fit(X, np.log(np.asarray(y, float) / size))
        return self

    def predict(self, X):
        return np.exp(self.estimator_.predict(X)) * X["size_m2"].astype(float).to_numpy()


def _gbm_pre() -> ColumnTransformer:
    return ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
         ("num", "passthrough", NUMERIC)],
        verbose_feature_names_out=False,
    )


def make_gbm(loss: str = "squared_error", quantile: float | None = None, seed: int = 0) -> PricePerM2Regressor:
    """Gradient boosting on log(price per m2). ``loss='quantile'`` gives a quantile model."""
    kwargs: dict[str, Any] = dict(
        loss=loss, learning_rate=0.05, max_iter=400, max_leaf_nodes=8, min_samples_leaf=20,
        l2_regularization=0.1, categorical_features=[0, 1], random_state=seed,
    )
    if quantile is not None:
        kwargs["quantile"] = quantile
    return PricePerM2Regressor(Pipeline([
        ("features", FunctionTransformer(engineer)),
        ("pre", _gbm_pre()),
        ("model", HistGradientBoostingRegressor(**kwargs)),
    ]))


def conformal_adjustment(y, lo, hi, level: float) -> float:
    """Conformalized quantile regression (CQR) score in log space.

    Returns q such that [lo*exp(-q), hi*exp(q)] has finite-sample coverage of
    about ``level`` on exchangeable data.
    """
    y, lo, hi = (np.log(np.asarray(a, float)) for a in (y, lo, hi))
    scores = np.maximum(lo - y, y - hi)
    n = len(scores)
    k = min(n, int(np.ceil((n + 1) * level)))
    return float(np.sort(scores)[k - 1])


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    err = y_pred - y_true
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "MAE": float(np.mean(np.abs(err))),
        "MAPE": float(np.mean(np.abs(err) / y_true) * 100),
        "MedAPE": float(np.median(np.abs(err) / y_true) * 100),
        "R2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
    }


def cross_validate(factory, X: pd.DataFrame, y: pd.Series, n_splits: int = 5, seed: int = 0) -> dict:
    """K-fold CV; returns per-fold metrics plus mean and std."""
    folds = []
    for tr, va in KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X):
        m = factory().fit(X.iloc[tr], y.iloc[tr])
        folds.append(regression_metrics(y.iloc[va], m.predict(X.iloc[va])))
    df = pd.DataFrame(folds)
    return {"folds": folds, "mean": df.mean().to_dict(), "std": df.std(ddof=1).to_dict()}


def interval_coverage(y, lo, hi) -> dict[str, float]:
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return {
        "coverage": float(np.mean((y >= lo) & (y <= hi))),
        "mean_width_pct": float(np.mean((hi - lo) / y) * 100),
    }


@dataclass
class AVMBundle:
    point: PricePerM2Regressor
    lower: PricePerM2Regressor
    upper: PricePerM2Regressor
    comps: CompsFinder
    reference: pd.DataFrame
    interval_level: float
    metrics: dict = field(default_factory=dict)
    importance: list = field(default_factory=list)
    interval_adjust_log: float = 0.0
    version: str = "1.0.0"
    holdout: dict = field(default_factory=dict, repr=False)

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[RAW_COLUMNS]
        p = self.point.predict(X)
        lo = self.lower.predict(X) * np.exp(-self.interval_adjust_log)
        hi = self.upper.predict(X) * np.exp(self.interval_adjust_log)
        # quantile models are trained separately; enforce lo <= p <= hi
        lo = np.minimum(lo, p)
        hi = np.maximum(hi, p)
        return pd.DataFrame({"estimate": p, "lower": lo, "upper": hi}, index=X.index)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: str | Path) -> "AVMBundle":
        obj = joblib.load(path)
        if not isinstance(obj, AVMBundle):
            raise TypeError("file does not contain an AVMBundle")
        return obj


def train_bundle(df: pd.DataFrame, interval_level: float = 0.80, cv_splits: int = 5,
                 seed: int = 0, run_cv: bool = True, n_repeats: int = 5) -> AVMBundle:
    """Full training run: CV comparison, holdout evaluation, final fit on all data."""
    X = df[RAW_COLUMNS]
    y = df[TARGET].astype(float)
    metrics: dict[str, Any] = {"n_rows": int(len(df))}
    if run_cv:
        metrics["cv_baseline"] = cross_validate(make_baseline, X, y, cv_splits, seed)
        metrics["cv_gbm"] = cross_validate(lambda: make_gbm(seed=seed), X, y, cv_splits, seed)

    a = (1 - interval_level) / 2
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed)
    # quantile models are calibrated on a slice of the training part (never on the test set)
    Xfit, Xcal, yfit, ycal = train_test_split(Xtr, ytr, test_size=0.25, random_state=seed + 1)
    base = make_baseline().fit(Xtr, ytr)
    gbm = make_gbm(seed=seed).fit(Xtr, ytr)
    lo = make_gbm("quantile", a, seed).fit(Xfit, yfit)
    hi = make_gbm("quantile", 1 - a, seed).fit(Xfit, yfit)
    q = conformal_adjustment(ycal, lo.predict(Xcal), hi.predict(Xcal), interval_level)
    p = gbm.predict(Xte)
    lo_te, hi_te = lo.predict(Xte), hi.predict(Xte)
    metrics["holdout_baseline"] = regression_metrics(yte, base.predict(Xte))
    metrics["holdout_gbm"] = regression_metrics(yte, p)
    metrics["holdout_interval_raw"] = interval_coverage(yte, np.minimum(lo_te, p), np.maximum(hi_te, p))
    metrics["holdout_interval"] = interval_coverage(
        yte, np.minimum(lo_te * np.exp(-q), p), np.maximum(hi_te * np.exp(q), p))
    metrics["holdout_interval"]["nominal"] = interval_level
    metrics["conformal_q_log"] = q
    importance = global_importance(gbm, Xte, yte, n_repeats=n_repeats, seed=seed)
    metrics["n_test"] = int(len(Xte))

    # final models on all data
    bundle = AVMBundle(
        point=make_gbm(seed=seed).fit(X, y),
        lower=make_gbm("quantile", a, seed).fit(X, y),
        upper=make_gbm("quantile", 1 - a, seed).fit(X, y),
        interval_adjust_log=q,
        comps=CompsFinder.fit(df),
        reference=reference_row(X),
        interval_level=interval_level,
        metrics=metrics,
        importance=importance,
    )
    bundle.holdout = {"y": yte.to_numpy(), "pred": p, "baseline": base.predict(Xte),
                      "lower": np.minimum(lo_te * np.exp(-q), p), "upper": np.maximum(hi_te * np.exp(q), p)}
    return bundle
