import pytest
from fastapi.testclient import TestClient

from avm.api import create_app


@pytest.fixture(scope="module")
def client(bundle):
    return TestClient(create_app(bundle=bundle))


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["interval_level"] == 0.8


def test_health_degraded_without_model(tmp_path):
    c = TestClient(create_app(model_path=tmp_path / "missing.joblib"))
    body = c.get("/health").json()
    assert body["status"] == "degraded" and body["model_loaded"] is False


def test_valuate_without_model_returns_503(tmp_path, prop):
    c = TestClient(create_app(model_path=tmp_path / "missing.joblib"))
    assert c.post("/valuate", json={"property": prop}).status_code == 503


def test_valuate_lazy_loads_saved_model(bundle, tmp_path, prop):
    path = bundle.save(tmp_path / "avm.joblib")
    c = TestClient(create_app(model_path=path))
    assert c.post("/valuate", json={"property": prop}).status_code == 200


def test_valuate_returns_estimate_interval_and_drivers(client, prop):
    r = client.post("/valuate", json={"property": prop})
    assert r.status_code == 200
    b = r.json()
    assert b["lower"] <= b["estimate"] <= b["upper"]
    assert b["price_per_m2"] == pytest.approx(b["estimate"] / prop["size_m2"], rel=1e-3)
    assert len(b["drivers"]) == 10
    total = sum(d["effect"] for d in b["drivers"]) + b["interaction_remainder"]
    assert total == pytest.approx(b["estimate"] - b["reference_estimate"], abs=15)


def test_valuate_explain_false(client, prop):
    b = client.post("/valuate", json={"property": prop, "explain": False}).json()
    assert b["drivers"] is None and b["reference_estimate"] is None


def test_bigger_and_better_homes_are_worth_more(client, prop):
    small = client.post("/valuate", json={"property": {**prop, "size_m2": 70, "bedrooms": 2}}).json()
    big = client.post("/valuate", json={"property": {**prop, "size_m2": 200, "bedrooms": 4}}).json()
    assert big["estimate"] > small["estimate"] * 1.5
    poor = client.post("/valuate", json={"property": {**prop, "condition": "poor"}}).json()
    exc = client.post("/valuate", json={"property": {**prop, "condition": "excellent"}}).json()
    assert exc["estimate"] > poor["estimate"]


@pytest.mark.parametrize("patch", [
    {"size_m2": -5},
    {"neighborhood": "Atlantis"},
    {"condition": "ruined"},
    {"bedrooms": 0},
    {"lat": 50.0},
    {"bathrooms": 6, "bedrooms": 2},
    {"size_m2": 30, "bedrooms": 5},
    {"garage": 2},
    {"year_built": 2030},
    {"pool": True},
])
def test_valuate_validation_errors(client, prop, patch):
    r = client.post("/valuate", json={"property": {**prop, **patch}})
    assert r.status_code == 422


def test_valuate_missing_field(client, prop):
    p = dict(prop)
    p.pop("lat")
    assert client.post("/valuate", json={"property": p}).status_code == 422


def test_comps_endpoint(client, prop):
    r = client.post("/comps", json={"property": prop, "k": 4})
    assert r.status_code == 200
    b = r.json()
    assert len(b["comps"]) == 4
    assert all(c["property_type"] == "townhouse" for c in b["comps"])
    vals = [c["size_adjusted_value"] for c in b["comps"]]
    assert min(vals) <= b["comps_value"] + 1 and b["comps_value"] <= max(vals) + 1


@pytest.mark.parametrize("k", [0, 21])
def test_comps_k_bounds(client, prop, k):
    assert client.post("/comps", json={"property": prop, "k": k}).status_code == 422


def test_openapi_lists_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/valuate", "/comps"} <= set(paths)
