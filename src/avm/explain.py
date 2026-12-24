"""Global (permutation) and local (reference-substitution) explanations."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .features import RAW_COLUMNS

# raw inputs explained together as one driver
GROUPS: dict[str, list[str]] = {
    "neighborhood": ["neighborhood"],
    "property_type": ["property_type"],
    "size_m2": ["size_m2"],
    "bedrooms": ["bedrooms"],
    "bathrooms": ["bathrooms"],
    "year_built": ["year_built"],
    "condition": ["condition"],
    "garage": ["garage"],
    "lot_size_m2": ["lot_size_m2"],
    "location": ["lat", "lon"],
}


def reference_row(X: pd.DataFrame) -> pd.DataFrame:
    """A 'typical home': median of numeric inputs, mode of categorical inputs."""
    ref = {}
    for c in RAW_COLUMNS:
        s = X[c]
        if not pd.api.types.is_numeric_dtype(s):
            ref[c] = s.mode().iloc[0]
        elif c in ("bedrooms", "bathrooms", "year_built", "garage"):
            ref[c] = int(round(float(s.median())))
        else:
            ref[c] = float(s.median())
    return pd.DataFrame([ref])[RAW_COLUMNS]


def global_importance(model, X: pd.DataFrame, y, n_repeats: int = 5, seed: int = 0) -> list[dict]:
    """Permutation importance on raw inputs, measured as MAE increase (currency units)."""
    r = permutation_importance(model, X[RAW_COLUMNS], y, scoring="neg_mean_absolute_error",
                               n_repeats=n_repeats, random_state=seed)
    rows = [
        {"feature": c, "mae_increase": float(m), "std": float(s)}
        for c, m, s in zip(RAW_COLUMNS, r.importances_mean, r.importances_std)
    ]
    return sorted(rows, key=lambda d: d["mae_increase"], reverse=True)


def local_contributions(model, x: pd.DataFrame, reference: pd.DataFrame) -> dict:
    """Approximate per-prediction drivers.

    For every driver group we swap the subject's value(s) for the 'typical home'
    value(s) and record how much the prediction changes. Positive = this input
    pushes the price above a typical home. Because the model is non-linear the
    contributions do not add up exactly; the remainder is reported as
    ``interaction_remainder`` so the totals always reconcile.
    """
    x = x[RAW_COLUMNS].iloc[[0]].reset_index(drop=True)
    pred = float(model.predict(x)[0])
    ref_pred = float(model.predict(reference[RAW_COLUMNS])[0])
    batch = []
    for cols in GROUPS.values():
        z = x.copy()
        for c in cols:
            z[c] = reference[c].iloc[0]
        batch.append(z)
    preds = model.predict(pd.concat(batch, ignore_index=True))
    contribs = {g: pred - float(p) for g, p in zip(GROUPS, preds)}
    remainder = (pred - ref_pred) - sum(contribs.values())
    ordered = dict(sorted(contribs.items(), key=lambda kv: abs(kv[1]), reverse=True))
    return {
        "prediction": pred,
        "reference_prediction": ref_pred,
        "contributions": ordered,
        "interaction_remainder": float(remainder),
    }
