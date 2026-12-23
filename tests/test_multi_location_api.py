"""Tests for simulated multi-location datasets and FastAPI backend endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.simulate import (
    CANTEEN_MODEL_PATH,
    LIBRARY_MODEL_PATH,
    MULTI_LOCATION_METRICS_PATH,
)

client = TestClient(app)


def test_simulated_artifacts_exist() -> None:
    """Ensure simulated models and metrics JSON were generated."""
    assert LIBRARY_MODEL_PATH.is_file()
    assert CANTEEN_MODEL_PATH.is_file()
    assert MULTI_LOCATION_METRICS_PATH.is_file()


def test_health_and_locations() -> None:
    """Verify health check and location metadata flags."""
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}

    locs_res = client.get("/api/locations")
    assert locs_res.status_code == 200
    locs = {item["key"]: item for item in locs_res.json()["locations"]}
    assert set(locs.keys()) == {"gym", "library", "canteen"}
    assert locs["gym"]["is_simulated"] is False
    assert locs["library"]["is_simulated"] is True
    assert locs["canteen"]["is_simulated"] is True


@pytest.mark.parametrize("location", ["gym", "library", "canteen"])
def test_forecast_endpoint(location: str) -> None:
    """Verify Live Forecast payload for real and simulated locations."""
    res = client.post(
        "/api/forecast",
        json={
            "location": location,
            "date": "2026-11-03",
            "minutes": 1050,
            "temperature": 68.0,
            "semester": "active",
            "is_holiday": False,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["location"] == location
    assert body["count"] >= 0
    assert body["lower"] <= body["count"] <= body["upper"]
    assert body["level"] in {"Low", "Medium", "High"}
    assert len(body["best_times"]) == 3
    assert len(body["timeline"]) == 48
    assert isinstance(body["advice"], str) and body["advice"]


def test_overview_endpoint() -> None:
    """Verify Campus Overview returns all 3 locations and quietest pick."""
    res = client.post(
        "/api/overview",
        json={
            "location": "gym",
            "date": "2026-11-03",
            "minutes": 1050,
            "temperature": 68.0,
            "semester": "active",
            "is_holiday": False,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert len(body["locations"]) == 3
    assert body["quietest_key"] in {"gym", "library", "canteen"}


def test_weekly_endpoint_with_finder() -> None:
    """Verify Weekly Planner matrix and custom slot finder filter."""
    res = client.post(
        "/api/weekly",
        json={
            "location": "library",
            "date": "2026-11-03",
            "minutes": 1050,
            "temperature": 68.0,
            "semester": "active",
            "is_holiday": False,
            "filter_days": [0, 1, 2, 3, 4],
            "start_hour": 16,
            "end_hour": 20,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert len(body["grid"]) == 24
    assert len(body["grid"][0]) == 7
    assert len(body["quietest"]) == 3
    assert len(body["busiest"]) == 3
    assert len(body["finder_results"]) == 5
    for slot in body["finder_results"]:
        assert slot["day_idx"] in {0, 1, 2, 3, 4}
        assert 16 <= slot["hour"] <= 20


def test_compare_endpoint() -> None:
    """Verify Compare endpoint combines all 3 places and two time slots."""
    res = client.post(
        "/api/compare",
        json={
            "date": "2026-11-03",
            "temperature": 68.0,
            "semester": "active",
            "is_holiday": False,
            "slot_a_minutes": 480,
            "slot_b_minutes": 1050,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert len(body["timeline"]) == 24
    assert len(body["slot_a"]["places"]) == 3
    assert len(body["slot_b"]["places"]) == 3


@pytest.mark.parametrize("location", ["gym", "library", "canteen"])
def test_insights_and_performance(location: str) -> None:
    """Verify Insights explanations and Model Performance payloads."""
    ins = client.get(f"/api/insights/{location}")
    assert ins.status_code == 200
    ins_body = ins.json()
    assert set(ins_body["explanations"].keys()) == {
        "hourly",
        "weekday",
        "month",
        "temperature",
        "semester",
        "holiday",
    }

    perf = client.get(f"/api/performance/{location}")
    assert perf.status_code == 200
    perf_body = perf.json()
    assert len(perf_body["model_comparison"]) >= 4
    assert len(perf_body["error_by_hour"]) > 0
    assert len(perf_body["actual_vs_predicted"]) > 0
    assert len(perf_body["feature_importance"]) > 0


def test_about_and_invalid_date() -> None:
    """Verify About disclosure and graceful 422 on invalid date input."""
    about = client.get("/api/about")
    assert about.status_code == 200
    sources = {s["location"]: s["is_simulated"] for s in about.json()["sources"]}
    assert sources == {"Gym": False, "Library": True, "Canteen": True}

    bad = client.post(
        "/api/forecast",
        json={"location": "gym", "date": "not-a-date", "minutes": 600},
    )
    assert bad.status_code == 422

