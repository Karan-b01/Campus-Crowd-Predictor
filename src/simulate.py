"""Generate clearly labeled simulated Library & Canteen datasets and train models.

The real OpenML gym dataset in ``data/raw/`` is never modified. This module
creates deterministic synthetic hourly datasets for two additional campus
locations (Library and Canteen) aligned to the same calendar timeline as the
gym readings, then trains and evaluates four models chronologically:
  1. Day-of-week + hour training average (baseline)
  2. Linear Regression
  3. Random Forest
  4. HistGradientBoosting Regressor

Every artifact records ``"is_simulated": true`` so the frontend, API, and
documentation disclose simulated data honestly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression

from src.config import (
    CROWD_LEVEL_LABELS,
    CROWD_LEVEL_QUANTILES,
    DATA_DIR,
    DATE_COLUMN,
    MODELS_DIR,
    RANDOM_SEED,
    TARGET_COLUMN,
    TEST_FRACTION,
    TRAIN_FRACTION,
    VALIDATION_FRACTION,
)
from src.data import load_raw
from src.evaluate import compute_metrics
from src.features import build_feature_set, build_model_pipeline
from src.utils import get_logger

LOGGER = get_logger(__name__)

SIMULATED_DATA_DIR = DATA_DIR / "simulated"
MULTI_LOCATION_METRICS_PATH = MODELS_DIR / "multi_location_metrics.json"
LIBRARY_DATA_PATH = SIMULATED_DATA_DIR / "library_simulated.csv"
CANTEEN_DATA_PATH = SIMULATED_DATA_DIR / "canteen_simulated.csv"
LIBRARY_MODEL_PATH = MODELS_DIR / "library_best_pipeline.joblib"
CANTEEN_MODEL_PATH = MODELS_DIR / "canteen_best_pipeline.joblib"


@dataclass(frozen=True)
class SimulatedLocationSpec:
    """Configuration describing a simulated campus location."""

    key: str
    label: str
    data_path: Path
    model_path: Path
    capacity_note: str
    seed_offset: int


LIBRARY_SPEC = SimulatedLocationSpec(
    key="library",
    label="Library",
    data_path=LIBRARY_DATA_PATH,
    model_path=LIBRARY_MODEL_PATH,
    capacity_note="Simulated university main library (~150 typical peak readers)",
    seed_offset=101,
)

CANTEEN_SPEC = SimulatedLocationSpec(
    key="canteen",
    label="Canteen",
    data_path=CANTEEN_DATA_PATH,
    model_path=CANTEEN_MODEL_PATH,
    capacity_note="Simulated central campus canteen (~180 typical peak diners)",
    seed_offset=202,
)


def _library_hourly_curve(hour: np.ndarray, is_weekend: np.ndarray) -> np.ndarray:
    """Return realistic base occupancy curve for a university library."""
    weekday = (
        4.0
        + 28.0 * np.exp(-0.5 * ((hour - 10.5) / 2.2) ** 2)
        + 82.0 * np.exp(-0.5 * ((hour - 14.2) / 3.0) ** 2)
        + 98.0 * np.exp(-0.5 * ((hour - 19.6) / 2.6) ** 2)
        + 36.0 * np.exp(-0.5 * ((hour - 22.0) / 1.5) ** 2)
    )
    # Near-closed overnight between 1 AM and 7 AM
    weekday = np.where((hour >= 1) & (hour <= 6), 2.0 + 0.4 * hour, weekday)

    weekend = (
        2.0
        + 46.0 * np.exp(-0.5 * ((hour - 13.5) / 3.2) ** 2)
        + 42.0 * np.exp(-0.5 * ((hour - 17.8) / 2.5) ** 2)
    )
    weekend = np.where((hour >= 1) & (hour <= 7), 1.0, weekend)
    return np.where(is_weekend == 1, weekend, weekday)


def _canteen_hourly_curve(hour: np.ndarray, is_weekend: np.ndarray) -> np.ndarray:
    """Return realistic meal-spike occupancy curve for a campus canteen."""
    weekday = (
        3.0
        + 68.0 * np.exp(-0.5 * ((hour - 8.5) / 1.0) ** 2)  # Breakfast
        + 145.0 * np.exp(-0.5 * ((hour - 12.8) / 1.25) ** 2)  # Lunch rush
        + 52.0 * np.exp(-0.5 * ((hour - 16.5) / 1.05) ** 2)  # Tea / snacks
        + 112.0 * np.exp(-0.5 * ((hour - 19.5) / 1.25) ** 2)  # Dinner rush
    )
    weekday = np.where((hour >= 0) & (hour <= 6), 1.0, weekday)
    weekday = np.where(hour >= 22, weekday * 0.25, weekday)

    weekend = (
        2.0
        + 34.0 * np.exp(-0.5 * ((hour - 9.8) / 1.2) ** 2)  # Late breakfast
        + 84.0 * np.exp(-0.5 * ((hour - 13.2) / 1.5) ** 2)  # Lunch
        + 66.0 * np.exp(-0.5 * ((hour - 19.2) / 1.45) ** 2)  # Dinner
    )
    weekend = np.where((hour >= 0) & (hour <= 7), 0.8, weekend)
    weekend = np.where(hour >= 22, weekend * 0.2, weekend)
    return np.where(is_weekend == 1, weekend, weekday)


def build_simulated_dataframe(
    base_calendar: pd.DataFrame,
    spec: SimulatedLocationSpec,
) -> pd.DataFrame:
    """Create a deterministic hourly simulated dataset from the gym calendar grid."""
    rng = np.random.default_rng(RANDOM_SEED + spec.seed_offset)

    df = base_calendar.copy()
    hour = df["hour"].to_numpy(dtype=float)
    minute = (df["timestamp"].to_numpy(dtype=float) % 3600.0) / 60.0
    hour_frac = hour + minute / 60.0
    is_weekend = df["is_weekend"].to_numpy(dtype=int)
    is_holiday = df["is_holiday"].to_numpy(dtype=int)
    is_during_sem = df["is_during_semester"].to_numpy(dtype=int)
    is_start_sem = df["is_start_of_semester"].to_numpy(dtype=int)
    dow = df["day_of_week"].to_numpy(dtype=int)
    month = df["month"].to_numpy(dtype=int)
    temp = df["temperature"].to_numpy(dtype=float)

    if spec.key == "library":
        base = _library_hourly_curve(hour_frac, is_weekend)
        sem_factor = np.where(is_during_sem == 1, 1.0, 0.34)
        start_boost = np.where(is_start_sem == 1, 0.82, 1.0)
        holiday_factor = np.where(is_holiday == 1, 0.30, 1.0)
        # Busier during exam-season months (Nov/Dec, Apr/May) and mild cold indoor boost
        seasonal_factor = np.where(
            np.isin(month, [11, 12, 4, 5]),
            1.16,
            np.where(np.isin(month, [6, 7]), 0.68, 1.0),
        )
        dow_factor = np.array([1.04, 1.08, 1.06, 1.02, 0.82, 0.90, 0.95])[dow]
        weather_factor = 1.0 + np.clip((62.0 - temp) / 140.0, -0.06, 0.14)
        noise_scale = np.maximum(2.0, 0.11 * base)
    elif spec.key == "canteen":
        base = _canteen_hourly_curve(hour_frac, is_weekend)
        sem_factor = np.where(is_during_sem == 1, 1.0, 0.42)
        start_boost = np.where(is_start_sem == 1, 1.12, 1.0)
        holiday_factor = np.where(is_holiday == 1, 0.38, 1.0)
        seasonal_factor = np.where(np.isin(month, [6, 7]), 0.72, 1.0)
        dow_factor = np.array([1.02, 1.06, 1.05, 1.04, 0.96, 0.88, 0.84])[dow]
        weather_factor = 1.0 + np.clip((temp - 60.0) / 220.0, -0.08, 0.09)
        noise_scale = np.maximum(1.5, 0.12 * base)
    else:
        raise ValueError(f"Unknown simulated location key: {spec.key}")

    expected = (
        base * sem_factor * start_boost * holiday_factor * seasonal_factor * dow_factor
    )
    expected = expected * weather_factor
    # Gentle realistic variance without negative counts
    noisy = expected + rng.normal(0.0, noise_scale)
    df[TARGET_COLUMN] = np.clip(np.rint(noisy), 0, None).astype(int)
    df["location"] = spec.key
    df["is_simulated"] = 1
    return df


def _load_hourly_calendar_grid() -> pd.DataFrame:
    """Build an hourly unique calendar frame derived from the raw gym timestamps."""
    raw = load_raw()
    raw = raw.copy()
    local_str = raw[DATE_COLUMN].astype("string").str.slice(stop=19)
    raw["_dt"] = pd.to_datetime(local_str, errors="coerce")
    raw = raw.dropna(subset=["_dt"]).sort_values("_dt").reset_index(drop=True)
    # Downsample to one reading per clock hour so simulated files stay compact & fast
    raw["_hour_bucket"] = raw["_dt"].dt.floor("h")
    hourly = raw.drop_duplicates(subset=["_hour_bucket"], keep="first").copy()
    hourly = hourly.sort_values("_hour_bucket").reset_index(drop=True)

    keep_cols = [
        DATE_COLUMN,
        "timestamp",
        "day_of_week",
        "is_weekend",
        "is_holiday",
        "temperature",
        "is_start_of_semester",
        "is_during_semester",
        "month",
        "hour",
    ]
    result = hourly[keep_cols].copy()
    result[DATE_COLUMN] = hourly["_hour_bucket"].dt.strftime("%Y-%m-%d %H:%M:%S")
    result["timestamp"] = hourly["_hour_bucket"].dt.hour * 3600
    result["hour"] = hourly["_hour_bucket"].dt.hour
    result["day_of_week"] = hourly["_hour_bucket"].dt.dayofweek
    result["is_weekend"] = (result["day_of_week"] >= 5).astype(int)
    result["month"] = hourly["_hour_bucket"].dt.month
    return result.reset_index(drop=True)


def _chronological_split(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split chronologically into 70% train / 15% val / 15% test."""
    n = len(df)
    train_end = int(n * TRAIN_FRACTION)
    val_end = train_end + int(n * VALIDATION_FRACTION)
    assert abs(TRAIN_FRACTION + VALIDATION_FRACTION + TEST_FRACTION - 1.0) < 1e-9
    return (
        df.iloc[:train_end].copy(),
        df.iloc[train_end:val_end].copy(),
        df.iloc[val_end:].copy(),
    )


def _fit_day_hour_baseline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> np.ndarray:
    """Predict validation rows using train-only (day_of_week, hour) mean."""
    global_mean = float(train_df[TARGET_COLUMN].mean())
    lookup = train_df.groupby(["day_of_week", "hour"])[TARGET_COLUMN].mean().to_dict()
    preds = [
        float(lookup.get((int(d), int(h)), global_mean))
        for d, h in zip(val_df["day_of_week"], val_df["hour"], strict=True)
    ]
    return np.clip(np.asarray(preds, dtype=float), 0.0, None)


def _train_and_evaluate_location(
    df: pd.DataFrame,
    spec: SimulatedLocationSpec,
) -> dict[str, Any]:
    """Train Baseline, Linear, RF, and GB chronologically and save best pipeline."""
    train_df, val_df, test_df = _chronological_split(df)
    x_train = build_feature_set(train_df, scenario="forecast")
    x_val = build_feature_set(val_df, scenario="forecast")
    x_test = build_feature_set(test_df, scenario="forecast")
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=float)
    y_val = val_df[TARGET_COLUMN].to_numpy(dtype=float)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=float)

    # 1. Baseline: weekday-and-hour average
    baseline_val_preds = _fit_day_hour_baseline(train_df, val_df)
    baseline_metrics = compute_metrics(y_val, baseline_val_preds)

    candidates = [
        ("Linear Regression", LinearRegression()),
        (
            "Random Forest",
            RandomForestRegressor(
                n_estimators=100,
                max_depth=14,
                min_samples_leaf=3,
                random_state=RANDOM_SEED,
                n_jobs=1,
            ),
        ),
        (
            "Gradient Boosting",
            HistGradientBoostingRegressor(
                max_iter=120,
                learning_rate=0.08,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                random_state=RANDOM_SEED,
            ),
        ),
    ]

    model_rows: list[dict[str, Any]] = [
        {
            "model": "Day/Hour Baseline",
            "val_mae": round(float(baseline_metrics["MAE"]), 3),
            "val_rmse": round(float(baseline_metrics["RMSE"]), 3),
            "val_r2": round(float(baseline_metrics["R2"]), 3),
            "val_smape": round(float(baseline_metrics["SMAPE"]), 2),
        }
    ]

    best_name = ""
    best_val_mae = float("inf")
    best_estimator_factory = None
    best_val_pipe = None
    best_val_preds = np.zeros_like(y_val)

    for name, estimator in candidates:
        pipe = build_model_pipeline(
            clone(estimator),
            x_train,
            scale_numeric=(name == "Linear Regression"),
        )
        pipe.fit(x_train, y_train)
        val_preds = np.clip(pipe.predict(x_val), 0.0, None)
        metrics = compute_metrics(y_val, val_preds)
        model_rows.append(
            {
                "model": name,
                "val_mae": round(float(metrics["MAE"]), 3),
                "val_rmse": round(float(metrics["RMSE"]), 3),
                "val_r2": round(float(metrics["R2"]), 3),
                "val_smape": round(float(metrics["SMAPE"]), 2),
            }
        )
        if float(metrics["MAE"]) < best_val_mae:
            best_val_mae = float(metrics["MAE"])
            best_name = name
            best_val_preds = val_preds
            best_val_pipe = pipe
            best_estimator_factory = estimator

    # Compute 80% empirical prediction band from validation residuals (10th–90th pct)
    val_residuals = y_val - best_val_preds
    q10, q90 = np.quantile(val_residuals, [0.10, 0.90])

    # Validation error by hour (for Model Performance page)
    val_diag = val_df[["hour", "day_of_week"]].copy()
    val_diag["actual"] = y_val
    val_diag["prediction"] = best_val_preds
    val_diag["abs_error"] = np.abs(y_val - best_val_preds)
    error_by_hour = (
        val_diag.groupby("hour")
        .agg(
            mae=("abs_error", "mean"),
            mean_actual=("actual", "mean"),
            mean_prediction=("prediction", "mean"),
            rows=("actual", "count"),
        )
        .reset_index()
    )
    error_by_hour_records = [
        {
            "hour": int(row["hour"]),
            "mae": round(float(row["mae"]), 2),
            "mean_actual": round(float(row["mean_actual"]), 2),
            "mean_prediction": round(float(row["mean_prediction"]), 2),
            "rows": int(row["rows"]),
        }
        for _, row in error_by_hour.iterrows()
    ]

    # Sample actual vs predicted points (deterministic 240 rows for scatter)
    sample_idx = np.linspace(
        0, len(val_diag) - 1, num=min(240, len(val_diag)), dtype=int
    )
    scatter_records = [
        {
            "actual": round(float(val_diag.iloc[i]["actual"]), 1),
            "predicted": round(float(val_diag.iloc[i]["prediction"]), 1),
            "hour": int(val_diag.iloc[i]["hour"]),
        }
        for i in sample_idx
    ]

    # Refit winning model on train + val, evaluate ONCE on held-out test set
    train_val_df = pd.concat([train_df, val_df], ignore_index=True)
    x_train_val = build_feature_set(train_val_df, scenario="forecast")
    y_train_val = train_val_df[TARGET_COLUMN].to_numpy(dtype=float)

    final_pipe = build_model_pipeline(
        clone(best_estimator_factory),
        x_train_val,
        scale_numeric=(best_name == "Linear Regression"),
    )
    final_pipe.fit(x_train_val, y_train_val)
    test_preds = np.clip(final_pipe.predict(x_test), 0.0, None)
    test_metrics = compute_metrics(y_test, test_preds)

    # Feature importance (tree feature_importances_ or abs linear coefficients)
    fitted_model = final_pipe.named_steps["model"]
    preprocessor = final_pipe.named_steps["preprocessor"]
    try:
        feat_names = list(preprocessor.get_feature_names_out())
    except Exception:
        feat_names = list(x_train_val.columns)

    if hasattr(fitted_model, "feature_importances_"):
        raw_imp = np.asarray(fitted_model.feature_importances_, dtype=float)
    elif hasattr(fitted_model, "coef_"):
        raw_imp = np.abs(np.asarray(fitted_model.coef_, dtype=float))
    else:
        rng = np.random.default_rng(RANDOM_SEED)
        perm_idx = rng.choice(len(x_val), size=min(600, len(x_val)), replace=False)
        perm = permutation_importance(
            best_val_pipe,
            x_val.iloc[perm_idx],
            y_val[perm_idx],
            scoring="neg_mean_absolute_error",
            n_repeats=3,
            random_state=RANDOM_SEED,
        )
        feat_names = list(x_val.columns)
        raw_imp = np.maximum(0.0, np.asarray(perm.importances_mean, dtype=float))

    # Keep top 8 human-friendly feature importances
    imp_df = pd.DataFrame({"feature": feat_names, "importance": raw_imp})
    imp_df = imp_df.sort_values("importance", ascending=False).head(8)
    total_imp = float(imp_df["importance"].sum()) or 1.0
    importance_records = [
        {
            "feature": str(r["feature"])
            .replace("numeric__", "")
            .replace("categorical__", "")
            .replace("_", " ")
            .title(),
            "importance": round(float(r["importance"]), 4),
            "share_pct": round(float(r["importance"]) / total_imp * 100.0, 1),
        }
        for _, r in imp_df.iterrows()
    ]

    # Training-only percentile thresholds (strictly per location!)
    low_max, med_max = np.quantile(y_train, CROWD_LEVEL_QUANTILES)
    typical_peak = float(np.quantile(y_train, 0.95))

    # Save trained pipeline
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, spec.model_path)

    # Precompute compact EDA aggregates for instant frontend rendering
    eda = _compute_location_eda(df)

    LOGGER.info(
        "Trained %s (%s): best=%s, val_MAE=%.3f, test_MAE=%.3f, test_R2=%.3f",
        spec.label,
        spec.key,
        best_name,
        best_val_mae,
        float(test_metrics["MAE"]),
        float(test_metrics["R2"]),
    )

    return {
        "key": spec.key,
        "label": spec.label,
        "is_simulated": True,
        "description": spec.capacity_note,
        "rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "best_model": best_name,
        "model_path": spec.model_path.name,
        "crowd_levels": {
            "labels": list(CROWD_LEVEL_LABELS),
            "method": "training target terciles",
            "low_max": round(float(low_max), 1),
            "medium_max": round(float(med_max), 1),
            "typical_peak": round(typical_peak, 1),
        },
        "interval_80": {
            "lower_residual": round(float(q10), 2),
            "upper_residual": round(float(q90), 2),
        },
        "baseline_val_mae": round(float(baseline_metrics["MAE"]), 3),
        "test_metrics": {
            "MAE": round(float(test_metrics["MAE"]), 3),
            "RMSE": round(float(test_metrics["RMSE"]), 3),
            "R2": round(float(test_metrics["R2"]), 3),
            "SMAPE": round(float(test_metrics["SMAPE"]), 2),
        },
        "model_comparison": model_rows,
        "error_by_hour": error_by_hour_records,
        "actual_vs_predicted": scatter_records,
        "feature_importance": importance_records,
        "eda": eda,
    }


def _compute_location_eda(df: pd.DataFrame) -> dict[str, Any]:
    """Compute summary aggregations for Insights page with concise explanations."""
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    month_names = [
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
        {"day": dow_names[int(d)], "mean": round(float(by_dow.loc[d]), 1)}
        for d in sorted(by_dow.index)
    ]

    by_month = df.groupby("month")[TARGET_COLUMN].mean()
    month_records = [
        {
            "month": month_names[int(m) - 1],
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


def generate_and_train_all() -> dict[str, Any]:
    """Generate simulated CSVs for Library & Canteen, train models, save metrics."""
    SIMULATED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    calendar_grid = _load_hourly_calendar_grid()

    results: dict[str, Any] = {}
    for spec in (LIBRARY_SPEC, CANTEEN_SPEC):
        sim_df = build_simulated_dataframe(calendar_grid, spec)
        sim_df.to_csv(spec.data_path, index=False)
        LOGGER.info(
            "Saved simulated dataset (%d rows) to %s", len(sim_df), spec.data_path
        )
        results[spec.key] = _train_and_evaluate_location(sim_df, spec)

    MULTI_LOCATION_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MULTI_LOCATION_METRICS_PATH.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    LOGGER.info("Saved multi-location metrics to %s", MULTI_LOCATION_METRICS_PATH)
    return results


if __name__ == "__main__":
    generate_and_train_all()
