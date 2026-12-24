import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from avm.data import generate_listings  # noqa: E402
from avm.model import train_bundle  # noqa: E402


@pytest.fixture(scope="session")
def listings():
    return generate_listings(n=900, seed=7)


@pytest.fixture(scope="session")
def bundle(listings):
    return train_bundle(listings, interval_level=0.8, run_cv=False, n_repeats=2)


@pytest.fixture()
def prop():
    return {"neighborhood": "Riverside", "property_type": "townhouse", "size_m2": 120, "bedrooms": 3,
            "bathrooms": 2, "year_built": 2004, "condition": "good", "garage": 1, "lot_size_m2": 220,
            "lat": 44.978, "lon": 10.031}
