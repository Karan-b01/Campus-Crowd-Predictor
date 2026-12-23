"""FastAPI backend serving multi-location campus crowd forecasts and analytics.

Reuses the existing trained real Gym pipeline (`models/best_tuned_forecast_*`)
plus the clearly labeled simulated Library and Canteen pipelines produced by
`src/simulate.py`. Every simulated dataset is flagged with `is_simulated: true`.
"""

from __future__ import annotations

import json
from datetime import date as Date
from datetime import datetime as DateTime
from datetime import timedelta
from functools import lru_cache
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import (
    DATE_COLUMN,
    EVALUATION_ERROR_TABLE_PATH,
    EVALUATION_PREDICTIONS_PATH,
    EVALUATION_SHAP_IMPORTANCE_PATH,
    MODELS_DIR,
    PREDICTION_INTERVAL_PATH,
    PREDICTION_MINIMUM,
    PROJECT_ROOT,
    TARGET_COLUMN,
    TUNED_BEST_MODEL_PATH,
    TUNED_MODEL_METADATA_PATH,
)
from src.data import load_raw
from src.features import build_feature_set
from src.models import predict_features
from src.simulate import (
    CANTEEN_MODEL_PATH,
    LIBRARY_MODEL_PATH,
    MULTI_LOCATION_METRICS_PATH,
)

LocationKey = Literal["gym", "library", "canteen"]
SemesterMode = Literal["active", "start", "break"]

OPEN_HOUR = 6
CLOSE_HOUR = 23
DAY_NAMES = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]
DAY_SHORT = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTH_SHORT = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]


# -----------------------------------------------------------------------------
# Request Models
# -----------------------------------------------------------------------------


class ForecastContext(BaseModel):
    """Shared global controls sent by every dashboard page."""

    location: LocationKey = "gym"
    date: str = Field(default="2026-11-03", description="ISO date YYYY-MM-DD")
    minutes: int = Field(
        default=1050, ge=0, le=1430, description="Minutes from midnight"
    )
    temperature: float = Field(default=68.0, ge=-10.0, le=120.0)
    semester: SemesterMode = "active"
    is_holiday: bool = False


class WeeklyRequest(ForecastContext):
    """Weekly planner request including optional slot finder filters."""

    filter_days: list[int] = Field(
        default_factory=lambda: [0, 1, 2, 3, 4],
        description="0=Monday .. 6=Sunday",
    )
    start_hour: int = Field(default=16, ge=0, le=23)
    end_hour: int = Field(default=20, ge=0, le=23)


class CompareRequest(BaseModel):
    """Compare all 3 locations plus two side-by-side time slots."""

    date: str = "2026-11-03"
    temperature: float = Field(default=68.0, ge=-10.0, le=120.0)
    semester: SemesterMode = "active"
    is_holiday: bool = False
    slot_a_minutes: int = Field(default=480, ge=0, le=1430)
    slot_b_minutes: int = Field(default=1050, ge=0, le=1430)


# -----------------------------------------------------------------------------
# Cached Artifact Registry
# -----------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _load_registry() -> dict[str, dict[str, Any]]:
    """Load real Gym and simulated Library/Canteen models and metadata once."""
    if not TUNED_BEST_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Missing Gym model at {TUNED_BEST_MODEL_PATH}. Run `make tune` first."
        )
    if not MULTI_LOCATION_METRICS_PATH.is_file():
        raise FileNotFoundError(
            f"Missing simulated metrics at {MULTI_LOCATION_METRICS_PATH}. "
            "Run `python -m src.simulate`."
        )

    gym_pipe = joblib.load(TUNED_BEST_MODEL_PATH)
    gym_meta = json.loads(TUNED_MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    gym_intervals = json.loads(PREDICTION_INTERVAL_PATH.read_text(encoding="utf-8"))
    # Use the honest 80% interval (10th–90th residual quantiles) when present
    band_80 = gym_intervals.get("80_percent_interval", gym_intervals)
    gym_levels = gym_meta.get("crowd_levels", {})

    sim_all = json.loads(MULTI_LOCATION_METRICS_PATH.read_text(encoding="utf-8"))
    lib_pipe = joblib.load(LIBRARY_MODEL_PATH)
    can_pipe = joblib.load(CANTEEN_MODEL_PATH)

    return {
        "gym": {
            "key": "gym",
            "label": "Gym",
            "is_simulated": False,
            "source_label": "Real dataset · OpenML 43752",
            "description": "Campus fitness center (62,184 real 10-minute readings)",
            "pipeline": gym_pipe,
            "best_model": gym_meta.get("model_name", "Random Forest"),
            "low_max": float(gym_levels.get("low_max", 21.0)),
            "medium_max": float(gym_levels.get("medium_max", 43.0)),
            "typical_peak": 55.0,
            "lower_res": float(band_80.get("lower_residual", -25.24)),
            "upper_res": float(band_80.get("upper_residual", 4.40)),
            "meta": gym_meta,
            "interval_meta": gym_intervals,
        },
        "library": {
            "key": "library",
            "label": "Library",
            "is_simulated": True,
            "source_label": "Simulated data",
            "description": sim_all["library"]["description"],
            "pipeline": lib_pipe,
            "best_model": sim_all["library"]["best_model"],
            "low_max": float(sim_all["library"]["crowd_levels"]["low_max"]),
            "medium_max": float(sim_all["library"]["crowd_levels"]["medium_max"]),
            "typical_peak": float(sim_all["library"]["crowd_levels"]["typical_peak"]),
            "lower_res": float(sim_all["library"]["interval_80"]["lower_residual"]),
            "upper_res": float(sim_all["library"]["interval_80"]["upper_residual"]),
            "meta": sim_all["library"],
        },
        "canteen": {
            "key": "canteen",
            "label": "Canteen",
            "is_simulated": True,
            "source_label": "Simulated data",
            "description": sim_all["canteen"]["description"],
            "pipeline": can_pipe,
            "best_model": sim_all["canteen"]["best_model"],
            "low_max": float(sim_all["canteen"]["crowd_levels"]["low_max"]),
            "medium_max": float(sim_all["canteen"]["crowd_levels"]["medium_max"]),
            "typical_peak": float(sim_all["canteen"]["crowd_levels"]["typical_peak"]),
            "lower_res": float(sim_all["canteen"]["interval_80"]["lower_residual"]),
            "upper_res": float(sim_all["canteen"]["interval_80"]["upper_residual"]),
            "meta": sim_all["canteen"],
        },
    }


def _parse_date(date_str: str) -> Date:
    """Parse ISO YYYY-MM-DD date string or raise HTTP 422."""
    try:
        return Date.fromisoformat(date_str)
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail=f"Invalid date '{date_str}'. Use YYYY-MM-DD."
        ) from exc


def _semester_flags(semester: SemesterMode) -> tuple[bool, bool]:
    """Return (is_during_semester, is_start_of_semester)."""
    if semester == "start":
        return True, True
    if semester == "break":
        return False, False
    return True, False


def _format_minutes(minutes: int) -> str:
    """Format minutes since midnight as '5:30 PM'."""
    h = minutes // 60
    m = minutes % 60
    dt = DateTime(2026, 1, 1, h, m)
    return dt.strftime("%I:%M %p").lstrip("0")


def _classify_level(count: float, entry: dict[str, Any]) -> tuple[str, str]:
    """Return (level_label, short_description) using location-specific terciles."""
    if count <= entry["low_max"]:
        return "Low", "Plenty of open space and minimal waiting."
    if count <= entry["medium_max"]:
        return "Medium", "Steady activity; popular spots may fill quickly."
    return "High", "Peak crowding; expect waits or limited seating."


def _make_calendar_frame(
    datetimes: list[DateTime],
    temperature: float,
    is_holiday: bool,
    is_during_semester: bool,
    is_start_of_semester: bool,
) -> pd.DataFrame:
    """Build raw input frame matching `src.features.build_feature_set`."""
    rows = []
    for dt in datetimes:
        ts = pd.Timestamp(dt)
        rows.append(
            {
                DATE_COLUMN: ts.strftime("%Y-%m-%d %H:%M:%S"),
                "timestamp": ts.hour * 3600 + ts.minute * 60 + ts.second,
                "day_of_week": ts.day_of_week,
                "is_weekend": int(ts.day_of_week >= 5),
                "is_holiday": int(is_holiday),
                "temperature": float(temperature),
                "is_start_of_semester": int(is_start_of_semester),
                "is_during_semester": int(is_during_semester),
                "month": ts.month,
                "hour": ts.hour,
            }
        )
    return pd.DataFrame(rows)


def _predict_batch(
    entry: dict[str, Any],
    datetimes: list[DateTime],
    temperature: float,
    is_holiday: bool,
    is_during_semester: bool,
    is_start_of_semester: bool,
) -> np.ndarray:
    """Predict non-negative counts for a list of datetimes."""
    frame = _make_calendar_frame(
        datetimes, temperature, is_holiday, is_during_semester, is_start_of_semester
    )
    feats = build_feature_set(frame, scenario="forecast")
    return predict_features(entry["pipeline"], feats)


def _bounds(count: float, entry: dict[str, Any]) -> tuple[float, float]:
    """Compute clipped 80% empirical prediction band."""
    low = min(count, max(PREDICTION_MINIMUM, count + entry["lower_res"]))
    high = max(count, max(PREDICTION_MINIMUM, count + entry["upper_res"]))
    return round(low, 1), round(high, 1)


def _build_day_curve(
    entry: dict[str, Any],
    d: Date,
    temperature: float,
    is_holiday: bool,
    is_during_semester: bool,
    is_start_of_semester: bool,
    step_minutes: int = 30,
) -> list[dict[str, Any]]:
    """Build full 24-hour curve for a location."""
    base = DateTime(d.year, d.month, d.day, 0, 0)
    dts = [base + timedelta(minutes=m) for m in range(0, 1440, step_minutes)]
    preds = _predict_batch(
        entry, dts, temperature, is_holiday, is_during_semester, is_start_of_semester
    )
    curve = []
    for m, val in zip(range(0, 1440, step_minutes), preds, strict=True):
        c = float(val)
        low, high = _bounds(c, entry)
        level, _ = _classify_level(c, entry)
        curve.append(
            {
                "minutes": m,
                "hour": round(m / 60.0, 2),
                "time_label": _format_minutes(m),
                "count": round(c, 1),
                "lower": low,
                "upper": high,
                "level": level,
            }
        )
    return curve


def _best_times_from_curve(
    curve: list[dict[str, Any]],
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Pick the quietest distinct whole-hour slots during operating hours."""
    hourly = [
        pt
        for pt in curve
        if OPEN_HOUR <= pt["hour"] <= CLOSE_HOUR and pt["minutes"] % 60 == 0
    ]
    if len(hourly) < limit:
        hourly = [pt for pt in curve if pt["minutes"] % 60 == 0] or curve
    best = sorted(hourly, key=lambda x: (x["count"], x["minutes"]))[:limit]
    best = sorted(best, key=lambda x: x["minutes"])
    return best


def _quietest_and_peak_windows(curve: list[dict[str, Any]]) -> dict[str, Any]:
    """Identify quietest 60-90 min window and busiest rush window."""
    operating = [pt for pt in curve if OPEN_HOUR <= pt["hour"] <= CLOSE_HOUR] or curve
    if len(operating) >= 3:
        best_slice = min(
            (operating[i : i + 3] for i in range(len(operating) - 2)),
            key=lambda s: sum(p["count"] for p in s) / len(s),
        )
        quiet_start = best_slice[0]["time_label"]
        quiet_end = best_slice[-1]["time_label"]
        quiet_avg = round(sum(p["count"] for p in best_slice) / len(best_slice), 1)
    else:
        mn = min(operating, key=lambda p: p["count"])
        quiet_start = mn["time_label"]
        quiet_end = mn["time_label"]
        quiet_avg = mn["count"]

    peak = max(operating, key=lambda p: p["count"])
    peak_start_min = max(0, peak["minutes"] - 60)
    peak_end_min = min(1430, peak["minutes"] + 60)
    peak_window_str = (
        f"{_format_minutes(peak_start_min)} to {_format_minutes(peak_end_min)}"
    )
    return {
        "quietest_window": f"{quiet_start} to {quiet_end}",
        "quietest_avg": quiet_avg,
        "peak_time": peak["time_label"],
        "peak_window": peak_window_str,
        "peak_count": round(peak["count"], 1),
    }


def _build_advice(location_label: str, level: str, windows: dict[str, Any]) -> str:
    """Produce short, practical visitor advice based on real prediction output."""
    if level == "Low":
        peak_n = int(round(windows["peak_count"]))
        return (
            f"Great time to head to the {location_label.lower()} — expect open space. "
            f"Crowd usually peaks around {windows['peak_time']} (~{peak_n} people)."
        )
    if level == "Medium":
        return (
            f"Manageable right now at the {location_label.lower()}. "
            f"For a quieter visit, aim for {windows['quietest_window']} "
            f"(~{int(round(windows['quietest_avg']))} people)."
        )
    return (
        f"Busy period at the {location_label.lower()} — consider shifting to "
        f"{windows['quietest_window']} (~{int(round(windows['quietest_avg']))} people) "
        "to avoid the rush."
    )


def _compute_local_drivers(
    entry: dict[str, Any],
    dt: DateTime,
    count: float,
    day_curve: list[dict[str, Any]],
    temperature: float,
    is_holiday: bool,
    is_during_sem: bool,
    is_start_sem: bool,
) -> list[dict[str, Any]]:
    """Compute concise sensitivity deltas comparing current inputs to baselines."""
    daily_mean = float(np.mean([p["count"] for p in day_curve]))
    time_delta = round(count - daily_mean, 1)

    sem_off = float(
        _predict_batch(entry, [dt], temperature, is_holiday, False, False)[0]
    )
    sem_delta = round(count - sem_off, 1) if is_during_sem else 0.0

    temp_ref = float(
        _predict_batch(entry, [dt], 65.0, is_holiday, is_during_sem, is_start_sem)[0]
    )
    temp_delta = round(count - temp_ref, 1)

    hol_off = float(
        _predict_batch(entry, [dt], temperature, False, is_during_sem, is_start_sem)[0]
    )
    hol_delta = round(count - hol_off, 1) if is_holiday else 0.0

    return [
        {"factor": "Time of day (vs daily mean)", "delta": time_delta},
        {"factor": "Semester active (vs break)", "delta": sem_delta},
        {"factor": "Temperature (vs 65°F)", "delta": temp_delta},
        {"factor": "Holiday effect (vs regular day)", "delta": hol_delta},
    ]


@lru_cache(maxsize=1)
def _load_gym_insights() -> dict[str, Any]:
    """Aggregate real Gym historical insights once from raw OpenML data."""
    df = load_raw().copy()
    by_hour = (
        df.groupby(["hour", "is_weekend"])[TARGET_COLUMN].mean().unstack(fill_value=0)
    )
    hourly_records = [
        {
            "hour": int(h),
            "weekday": round(
                float(by_hour.loc[h, 0]) if 0 in by_hour.columns else 0.0, 1
            ),
            "weekend": round(
                float(by_hour.loc[h, 1]) if 1 in by_hour.columns else 0.0, 1
            ),
        }
        for h in sorted(by_hour.index)
    ]

    by_dow = df.groupby("day_of_week")[TARGET_COLUMN].mean()
    dow_records = [
        {"day": DAY_SHORT[int(d)], "mean": round(float(by_dow.loc[d]), 1)}
        for d in sorted(by_dow.index)
    ]

    by_month = df.groupby("month")[TARGET_COLUMN].mean()
    month_records = [
        {
            "month": MONTH_SHORT[int(m) - 1],
            "month_num": int(m),
            "mean": round(float(by_month.loc[m]), 1),
        }
        for m in sorted(by_month.index)
    ]

    sem_means = df.groupby("is_during_semester")[TARGET_COLUMN].mean()
    holiday_means = df.groupby("is_holiday")[TARGET_COLUMN].mean()

    temp_bins = pd.cut(df["temperature"], bins=[-10, 45, 58, 70, 82, 120])
    temp_labels = ["<45°F", "45–58°F", "58–70°F", "70–82°F", "82+°F"]
    temp_group = df.groupby(temp_bins, observed=False)[TARGET_COLUMN].mean()
    temp_records = [
        {"band": lbl, "mean": round(float(val), 1) if pd.notna(val) else 0.0}
        for lbl, val in zip(temp_labels, temp_group.to_list(), strict=True)
    ]

    return {
        "by_hour": hourly_records,
        "by_weekday": dow_records,
        "by_month": month_records,
        "by_temp_band": temp_records,
        "semester_effect": {
            "active": round(float(sem_means.get(1, 0.0)), 1),
            "break": round(float(sem_means.get(0, 0.0)), 1),
        },
        "holiday_effect": {
            "regular": round(float(holiday_means.get(0, 0.0)), 1),
            "holiday": round(float(holiday_means.get(1, 0.0)), 1),
        },
    }


def _build_insight_explanations(label: str, eda: dict[str, Any]) -> dict[str, str]:
    """Generate concise, honest one-sentence explanations computed from real stats."""
    peak_wk = max(eda["by_hour"], key=lambda r: r["weekday"])
    quiet_wk = min(
        (r for r in eda["by_hour"] if OPEN_HOUR <= r["hour"] <= CLOSE_HOUR),
        key=lambda r: r["weekday"],
    )
    peak_day = max(eda["by_weekday"], key=lambda r: r["mean"])
    quiet_day = min(eda["by_weekday"], key=lambda r: r["mean"])
    peak_mo = max(eda["by_month"], key=lambda r: r["mean"])
    quiet_mo = min(eda["by_month"], key=lambda r: r["mean"])

    sem_act = eda["semester_effect"]["active"]
    sem_brk = eda["semester_effect"]["break"]
    hol_reg = eda["holiday_effect"]["regular"]
    hol_day = eda["holiday_effect"]["holiday"]
    top_temp = max(eda["by_temp_band"], key=lambda r: r["mean"])
    low_temp = min(eda["by_temp_band"], key=lambda r: r["mean"])

    return {
        "hourly": (
            f"Weekday crowd at the {label.lower()} peaks around {peak_wk['hour']}:00 "
            f"(~{peak_wk['weekday']:.0f} people) and bottoms out around "
            f"{quiet_wk['hour']}:00 (~{quiet_wk['weekday']:.0f})."
        ),
        "weekday": (
            f"{peak_day['day']} is the busiest day on average (~{peak_day['mean']:.1f} "
            f"people), while {quiet_day['day']} is quietest (~{quiet_day['mean']:.1f})."
        ),
        "month": (
            f"{peak_mo['month']} averages highest traffic (~{peak_mo['mean']:.1f}), "
            f"while {quiet_mo['month']} is the calmest month (~{quiet_mo['mean']:.1f})."
        ),
        "temperature": (
            f"Traffic peaks in the {top_temp['band']} band (~{top_temp['mean']:.1f}) "
            f"and dips lowest in {low_temp['band']} (~{low_temp['mean']:.1f})."
        ),
        "semester": (
            f"Active semester sessions average {sem_act:.1f} people compared with "
            f"{sem_brk:.1f} during academic breaks."
        ),
        "holiday": (
            f"Regular days average {hol_reg:.1f} people compared with {hol_day:.1f} on "
            "flagged campus/federal holidays."
        ),
    }


@lru_cache(maxsize=1)
def _load_gym_performance() -> dict[str, Any]:
    """Assemble real Gym model performance payload strictly from saved reports."""
    reg = _load_registry()["gym"]
    meta = reg["meta"]

    # Verified validation metrics from reports/baselines.md & model_comparison.md
    model_rows = [
        {
            "model": "Day/Hour Baseline",
            "val_mae": 7.901,
            "val_rmse": 11.033,
            "val_r2": 0.548,
            "val_smape": 64.04,
        },
        {
            "model": "Linear Regression",
            "val_mae": 19.421,
            "val_rmse": 21.497,
            "val_r2": -0.717,
            "val_smape": 85.97,
        },
        {
            "model": "Random Forest (Selected)",
            "val_mae": 17.284,
            "val_rmse": 23.053,
            "val_r2": -0.974,
            "val_smape": 78.69,
        },
        {
            "model": "Gradient Boosting (Poisson)",
            "val_mae": 17.459,
            "val_rmse": 22.572,
            "val_r2": -0.892,
            "val_smape": 78.92,
        },
        {
            "model": "Gradient Boosting (MSE)",
            "val_mae": 17.907,
            "val_rmse": 22.768,
            "val_r2": -0.926,
            "val_smape": 77.41,
        },
    ]

    error_by_hour = []
    if EVALUATION_ERROR_TABLE_PATH.is_file():
        err_df = pd.read_csv(EVALUATION_ERROR_TABLE_PATH)
        err_df = err_df[err_df["group_name"] == "hour"].copy()
        err_df["hour_num"] = err_df["group_value"].astype(int)
        err_df = err_df.sort_values("hour_num")
        error_by_hour = [
            {
                "hour": int(r["hour_num"]),
                "mae": round(float(r["MAE"]), 2),
                "mean_actual": round(float(r["mean_actual"]), 2),
                "mean_prediction": round(float(r["mean_prediction"]), 2),
                "rows": int(r["rows"]),
            }
            for _, r in err_df.iterrows()
        ]

    scatter = []
    if EVALUATION_PREDICTIONS_PATH.is_file():
        pred_df = pd.read_csv(EVALUATION_PREDICTIONS_PATH)
        idx = np.linspace(0, len(pred_df) - 1, num=min(240, len(pred_df)), dtype=int)
        scatter = [
            {
                "actual": round(float(pred_df.iloc[i]["actual"]), 1),
                "predicted": round(float(pred_df.iloc[i]["prediction"]), 1),
                "hour": int(pred_df.iloc[i]["hour"]),
            }
            for i in idx
        ]

    importance = []
    if EVALUATION_SHAP_IMPORTANCE_PATH.is_file():
        shap_df = pd.read_csv(EVALUATION_SHAP_IMPORTANCE_PATH).head(8)
        total = float(shap_df["mean_absolute_shap"].sum()) or 1.0
        importance = [
            {
                "feature": str(r["feature"])
                .replace("numeric__", "")
                .replace("categorical__", "")
                .replace("_", " ")
                .title(),
                "importance": round(float(r["mean_absolute_shap"]), 3),
                "share_pct": round(float(r["mean_absolute_shap"]) / total * 100.0, 1),
            }
            for _, r in shap_df.iterrows()
        ]

    test_m = meta.get("test_metrics", {})
    return {
        "location": "gym",
        "label": "Gym",
        "is_simulated": False,
        "best_model": meta.get("model_name", "Random Forest"),
        "rows": 62184,
        "train_rows": 43528,
        "val_rows": 9328,
        "test_rows": 9328,
        "baseline_val_mae": 7.901,
        "test_metrics": {
            "MAE": round(float(test_m.get("MAE", 11.9816)), 3),
            "RMSE": round(float(test_m.get("RMSE", 16.6492)), 3),
            "R2": round(float(test_m.get("R2", -0.3563)), 3),
            "SMAPE": round(float(test_m.get("SMAPE", 93.0045)), 2),
        },
        "model_comparison": model_rows,
        "error_by_hour": error_by_hour,
        "actual_vs_predicted": scatter,
        "feature_importance": importance,
        "importance_metric": "Mean |SHAP| (validation sample)",
        "honest_note": (
            "The real Gym dataset has a strong late-period evening attendance drop, so "
            "calendar-only models overpredict evenings on validation and test "
            "(negative R²). The simple train-only day/hour baseline achieved lower "
            "validation MAE (7.90) than the tuned Random Forest (17.28)."
        ),
    }


# -----------------------------------------------------------------------------
# FastAPI App
# -----------------------------------------------------------------------------

app = FastAPI(title="Campus Crowd Prediction API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.get("/api/locations")
def get_locations() -> dict[str, Any]:
    """Return metadata and threshold definitions for all 3 campus locations."""
    reg = _load_registry()
    return {
        "locations": [
            {
                "key": e["key"],
                "label": e["label"],
                "is_simulated": e["is_simulated"],
                "source_label": e["source_label"],
                "description": e["description"],
                "best_model": e["best_model"],
                "low_max": e["low_max"],
                "medium_max": e["medium_max"],
                "typical_peak": e["typical_peak"],
            }
            for e in (reg["gym"], reg["library"], reg["canteen"])
        ]
    }


@app.post("/api/forecast")
def forecast(ctx: ForecastContext) -> dict[str, Any]:
    """Generate full Live Forecast payload for one location."""
    reg = _load_registry()
    entry = reg[ctx.location]
    d = _parse_date(ctx.date)
    is_during, is_start = _semester_flags(ctx.semester)
    dt = DateTime(d.year, d.month, d.day, ctx.minutes // 60, ctx.minutes % 60)

    count = float(
        _predict_batch(
            entry, [dt], ctx.temperature, ctx.is_holiday, is_during, is_start
        )[0]
    )
    low, high = _bounds(count, entry)
    level, level_desc = _classify_level(count, entry)
    pct_of_peak = round(min(100.0, (count / entry["typical_peak"]) * 100.0), 1)

    curve = _build_day_curve(
        entry, d, ctx.temperature, ctx.is_holiday, is_during, is_start, step_minutes=30
    )
    windows = _quietest_and_peak_windows(curve)
    best_times = _best_times_from_curve(curve, limit=3)
    advice = _build_advice(entry["label"], level, windows)
    drivers = _compute_local_drivers(
        entry, dt, count, curve, ctx.temperature, ctx.is_holiday, is_during, is_start
    )

    hour = ctx.minutes // 60
    return {
        "location": entry["key"],
        "label": entry["label"],
        "is_simulated": entry["is_simulated"],
        "source_label": entry["source_label"],
        "date": ctx.date,
        "date_label": d.strftime("%a, %d %b %Y").replace(" 0", " "),
        "time_label": _format_minutes(ctx.minutes),
        "minutes": ctx.minutes,
        "is_off_hours": hour < OPEN_HOUR or hour >= CLOSE_HOUR,
        "headline": f"{level} crowd at {_format_minutes(ctx.minutes)}",
        "count": round(count, 1),
        "lower": low,
        "upper": high,
        "level": level,
        "level_description": level_desc,
        "pct_of_peak": pct_of_peak,
        "typical_peak": entry["typical_peak"],
        "low_max": entry["low_max"],
        "medium_max": entry["medium_max"],
        "windows": windows,
        "best_times": best_times,
        "advice": advice,
        "drivers": drivers,
        "timeline": curve,
    }


@app.post("/api/overview")
def overview(ctx: ForecastContext) -> dict[str, Any]:
    """Generate Campus Overview across Gym, Library, and Canteen."""
    reg = _load_registry()
    d = _parse_date(ctx.date)
    is_during, is_start = _semester_flags(ctx.semester)
    dt = DateTime(d.year, d.month, d.day, ctx.minutes // 60, ctx.minutes % 60)

    cards = []
    for key in ("gym", "library", "canteen"):
        entry = reg[key]
        count = float(
            _predict_batch(
                entry, [dt], ctx.temperature, ctx.is_holiday, is_during, is_start
            )[0]
        )
        level, desc = _classify_level(count, entry)
        pct_of_peak = round(min(100.0, (count / entry["typical_peak"]) * 100.0), 1)
        curve = _build_day_curve(
            entry,
            d,
            ctx.temperature,
            ctx.is_holiday,
            is_during,
            is_start,
            step_minutes=60,
        )
        best = _best_times_from_curve(curve, limit=1)[0]
        cards.append(
            {
                "key": key,
                "label": entry["label"],
                "is_simulated": entry["is_simulated"],
                "source_label": entry["source_label"],
                "count": round(count, 1),
                "level": level,
                "level_description": desc,
                "pct_of_peak": pct_of_peak,
                "typical_peak": entry["typical_peak"],
                "best_time": best["time_label"],
                "best_time_count": best["count"],
                "best_time_level": best["level"],
            }
        )

    # Compare by percentage of peak so Gym (~55 cap) vs Canteen (~180 cap) is fair
    quietest = min(cards, key=lambda c: c["pct_of_peak"])
    return {
        "date_label": d.strftime("%a, %d %b %Y").replace(" 0", " "),
        "time_label": _format_minutes(ctx.minutes),
        "quietest_key": quietest["key"],
        "quietest_label": quietest["label"],
        "locations": cards,
    }


@app.post("/api/weekly")
def weekly(req: WeeklyRequest) -> dict[str, Any]:
    """Generate 24x7 weekly heatmap matrix, extremes, and custom slot finder."""
    reg = _load_registry()
    entry = reg[req.location]
    d = _parse_date(req.date)
    is_during, is_start = _semester_flags(req.semester)

    monday = d - timedelta(days=d.weekday())
    dts: list[DateTime] = []
    meta_rows: list[tuple[int, int]] = []
    for day_idx in range(7):
        cur_day = monday + timedelta(days=day_idx)
        for hour in range(24):
            dts.append(DateTime(cur_day.year, cur_day.month, cur_day.day, hour, 0))
            meta_rows.append((day_idx, hour))

    preds = _predict_batch(
        entry, dts, req.temperature, req.is_holiday, is_during, is_start
    )

    grid: list[list[float]] = [[0.0] * 7 for _ in range(24)]
    all_slots = []
    for (day_idx, hour), val in zip(meta_rows, preds, strict=True):
        c = round(float(val), 1)
        grid[hour][day_idx] = c
        lvl, _ = _classify_level(c, entry)
        all_slots.append(
            {
                "day_idx": day_idx,
                "day": DAY_NAMES[day_idx],
                "day_short": DAY_SHORT[day_idx],
                "hour": hour,
                "time_label": _format_minutes(hour * 60),
                "count": c,
                "level": lvl,
            }
        )

    operating = [s for s in all_slots if OPEN_HOUR <= s["hour"] <= CLOSE_HOUR]
    quietest = sorted(operating, key=lambda s: s["count"])[:3]
    busiest = sorted(operating, key=lambda s: s["count"], reverse=True)[:3]

    # Custom finder (e.g., "weekdays between 4 PM and 8 PM")
    lo_h = min(req.start_hour, req.end_hour)
    hi_h = max(req.start_hour, req.end_hour)
    allowed_days = set(req.filter_days) if req.filter_days else set(range(7))
    matching = [
        s
        for s in all_slots
        if s["day_idx"] in allowed_days and lo_h <= s["hour"] <= hi_h
    ]
    finder_best = sorted(matching, key=lambda s: (s["count"], s["day_idx"], s["hour"]))[
        :5
    ]

    return {
        "location": entry["key"],
        "label": entry["label"],
        "is_simulated": entry["is_simulated"],
        "days": DAY_SHORT,
        "hours": list(range(24)),
        "grid": grid,
        "low_max": entry["low_max"],
        "medium_max": entry["medium_max"],
        "typical_peak": entry["typical_peak"],
        "quietest": quietest,
        "busiest": busiest,
        "finder_results": finder_best,
        "finder_summary": {
            "days": [DAY_SHORT[i] for i in sorted(allowed_days)],
            "start_label": _format_minutes(lo_h * 60),
            "end_label": _format_minutes(hi_h * 60),
            "total_matches": len(matching),
        },
    }


@app.post("/api/compare")
def compare(req: CompareRequest) -> dict[str, Any]:
    """Compare all 3 locations on one 24h chart and two time slots side by side."""
    reg = _load_registry()
    d = _parse_date(req.date)
    is_during, is_start = _semester_flags(req.semester)

    curves = {}
    for key in ("gym", "library", "canteen"):
        curves[key] = _build_day_curve(
            reg[key],
            d,
            req.temperature,
            req.is_holiday,
            is_during,
            is_start,
            step_minutes=60,
        )

    combined_timeline = []
    for i in range(len(curves["gym"])):
        combined_timeline.append(
            {
                "hour": curves["gym"][i]["hour"],
                "time_label": curves["gym"][i]["time_label"],
                "gym": curves["gym"][i]["count"],
                "library": curves["library"][i]["count"],
                "canteen": curves["canteen"][i]["count"],
            }
        )

    def _slot_snapshot(minutes: int) -> dict[str, Any]:
        dt = DateTime(d.year, d.month, d.day, minutes // 60, minutes % 60)
        places = []
        for key in ("gym", "library", "canteen"):
            entry = reg[key]
            c = float(
                _predict_batch(
                    entry, [dt], req.temperature, req.is_holiday, is_during, is_start
                )[0]
            )
            lvl, _ = _classify_level(c, entry)
            places.append(
                {
                    "key": key,
                    "label": entry["label"],
                    "is_simulated": entry["is_simulated"],
                    "count": round(c, 1),
                    "level": lvl,
                    "pct_of_peak": round(
                        min(100.0, (c / entry["typical_peak"]) * 100.0), 1
                    ),
                }
            )
        return {
            "minutes": minutes,
            "time_label": _format_minutes(minutes),
            "places": places,
        }

    return {
        "date_label": d.strftime("%a, %d %b %Y").replace(" 0", " "),
        "timeline": combined_timeline,
        "slot_a": _slot_snapshot(req.slot_a_minutes),
        "slot_b": _slot_snapshot(req.slot_b_minutes),
    }


@app.get("/api/insights/{location}")
def insights(location: LocationKey) -> dict[str, Any]:
    """Return historical insights with one-sentence explanations per chart."""
    reg = _load_registry()
    entry = reg[location]
    if location == "gym":
        eda = _load_gym_insights()
        rows = 62184
    else:
        eda = entry["meta"]["eda"]
        rows = int(entry["meta"]["rows"])

    return {
        "location": location,
        "label": entry["label"],
        "is_simulated": entry["is_simulated"],
        "source_label": entry["source_label"],
        "rows": rows,
        "eda": eda,
        "explanations": _build_insight_explanations(entry["label"], eda),
    }


@app.get("/api/performance/{location}")
def performance(location: LocationKey) -> dict[str, Any]:
    """Return comparison metrics, actual vs predicted, hourly error, and importance."""
    if location == "gym":
        return _load_gym_performance()

    entry = _load_registry()[location]
    meta = entry["meta"]
    return {
        "location": location,
        "label": entry["label"],
        "is_simulated": True,
        "best_model": meta["best_model"],
        "rows": meta["rows"],
        "train_rows": meta["train_rows"],
        "val_rows": meta["val_rows"],
        "test_rows": meta["test_rows"],
        "baseline_val_mae": meta["baseline_val_mae"],
        "test_metrics": meta["test_metrics"],
        "model_comparison": meta["model_comparison"],
        "error_by_hour": meta["error_by_hour"],
        "actual_vs_predicted": meta["actual_vs_predicted"],
        "feature_importance": meta["feature_importance"],
        "importance_metric": "Model importance / Permutation MAE drop",
        "honest_note": (
            f"The {entry['label']} dataset is simulated from structured schedule "
            "curves plus random noise, which explains why R² is very high. Treat "
            "these scores as pipeline verification rather than real-world accuracy."
        ),
    }


@app.get("/api/about")
def about() -> dict[str, Any]:
    """Return honest project methodology, data provenance, and limitations."""
    reg = _load_registry()
    gym_m = reg["gym"]["best_model"]
    lib_m = reg["library"]["best_model"]
    can_m = reg["canteen"]["best_model"]
    return {
        "title": "Campus Crowd Prediction",
        "problem": (
            "Students often walk to the gym, library, or canteen only to find long "
            "waits and full racks, desks, or tables. This tool predicts expected "
            "crowd levels using only advance information—date, time, temperature, "
            "semester status, and holiday flags—so students can pick quieter windows."
        ),
        "sources": [
            {
                "location": "Gym",
                "type": "Real dataset",
                "is_simulated": False,
                "details": (
                    "OpenML dataset ID 43752 ('Crowdedness at the Campus Gym'): "
                    "62,184 observations logged every ~10 minutes from August 2015 "
                    "through March 2017."
                ),
            },
            {
                "location": "Library",
                "type": "Simulated",
                "is_simulated": True,
                "details": (
                    "11,637 synthetic hourly rows aligned to the exact same calendar "
                    "timeline, modeling midday study plateaus, evening exam pushes, "
                    "and indoor cold-weather shifts."
                ),
            },
            {
                "location": "Canteen",
                "type": "Simulated",
                "is_simulated": True,
                "details": (
                    "11,637 synthetic hourly rows aligned to the same timeline, "
                    "modeling sharp breakfast, lunch, afternoon tea, and dinner peaks."
                ),
            },
        ],
        "method": [
            (
                "Strict chronological split: 70% train / 15% validation / 15% test "
                "(no random shuffling)."
            ),
            (
                "Leakage-free Forecast features only: clock hour, sin/cos cycles, "
                "minutes since midnight, weekday, weekend, holiday, month, season, "
                "semester flags, and temperature."
            ),
            (
                "Four-model benchmark per location: weekday-and-hour average baseline, "
                "Linear Regression, Random Forest, and Gradient Boosting."
            ),
            (
                "Separate Low / Medium / High crowd thresholds computed strictly from "
                "each location's training-set terciles."
            ),
            (
                "80% prediction bands calibrated from out-of-sample 10th–90th residual "
                "quantiles (never mixed with the test set)."
            ),
            (
                "FastAPI Python backend serving predictions from saved scikit-learn "
                "Pipelines to a React + Vite frontend."
            ),
        ],
        "limitations": [
            (
                "Only the Gym dataset is real-world; Library and Canteen are clearly "
                "flagged simulations for multi-location demonstration."
            ),
            (
                "Real Gym data exhibits a late-period evening attendance drop, "
                "yielding negative validation/test R² for calendar-only models."
            ),
            (
                "Unobserved events—exams, athletic games, equipment closures, or "
                "campus festivals—are not included in the input features."
            ),
            (
                "80% prediction ranges are empirical historical error bands, not "
                "strict probabilistic guarantees."
            ),
            f"Models loaded: Gym ({gym_m}), Library ({lib_m}), Canteen ({can_m}).",
        ],
        "saved_artifacts_dir": str(MODELS_DIR.relative_to(PROJECT_ROOT)),
    }


# -----------------------------------------------------------------------------
# Optional Static React Build Serving (for single-server production run)
# -----------------------------------------------------------------------------

WEB_DIST_DIR = PROJECT_ROOT / "web" / "dist"
if WEB_DIST_DIR.is_dir():
    assets_dir = WEB_DIST_DIR / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str) -> FileResponse:
        """Serve built React assets or fall back to index.html for SPA routes."""
        candidate = (WEB_DIST_DIR / full_path).resolve()
        if (
            full_path
            and str(candidate).startswith(str(WEB_DIST_DIR.resolve()))
            and candidate.is_file()
        ):
            return FileResponse(str(candidate))
        return FileResponse(str(WEB_DIST_DIR / "index.html"))
