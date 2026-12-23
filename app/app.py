"""GymForecaster - Campus Gym Crowd Prediction Application.

A polished neo-brutalist editorial Streamlit dashboard for predicting and
visualizing campus gym occupancy, planning workout times, exploring
historical attendance patterns, and inspecting model performance.
"""

from __future__ import annotations

import html
import sys
from datetime import date as Date
from datetime import datetime as DateTime
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

try:
    from app.components.best_times import render_best_times_card
    from app.components.charts import (
        render_daily_forecast_chart,
        render_weekly_heatmap_chart,
    )
    from app.components.drivers import render_prediction_drivers
    from app.components.eda_charts import (
        render_day_of_week_chart,
        render_hourly_weekday_weekend_chart,
        render_semester_comparison_chart,
        render_temperature_scatter_chart,
    )
    from app.components.gauge import render_peak_gauge
    from app.components.intro import show_intro
    from app.components.kpi_cards import render_kpi_hero
    from app.utils import (
        compute_prediction_drivers,
        find_visiting_recommendation,
        get_crowd_thresholds,
        load_cached_artifacts,
        load_cached_eda_data,
        predict_day_curve,
        predict_single,
        predict_weekly_matrix,
    )
except (ImportError, ModuleNotFoundError):
    from components.best_times import render_best_times_card
    from components.charts import (
        render_daily_forecast_chart,
        render_weekly_heatmap_chart,
    )
    from components.drivers import render_prediction_drivers
    from components.eda_charts import (
        render_day_of_week_chart,
        render_hourly_weekday_weekend_chart,
        render_semester_comparison_chart,
        render_temperature_scatter_chart,
    )
    from components.gauge import render_peak_gauge
    from components.intro import show_intro
    from components.kpi_cards import render_kpi_hero

    from utils import (
        compute_prediction_drivers,
        find_visiting_recommendation,
        get_crowd_thresholds,
        load_cached_artifacts,
        load_cached_eda_data,
        predict_day_curve,
        predict_single,
        predict_weekly_matrix,
    )

# Set page configuration
st.set_page_config(
    page_title="GymForecaster",
    page_icon="GF",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Play one-time animated intro curtain per browser session
show_intro()

# -----------------------------------------------------------------------------
# Style Injection
# -----------------------------------------------------------------------------
CSS_FILE = Path(__file__).resolve().parent / "assets" / "styles.css"
if CSS_FILE.is_file():
    with CSS_FILE.open(encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def _render_hero_banner(title: str, subtitle: str, chip: str | None = None) -> None:
    """Render the signature dark slate hero banner card."""
    chip_html = (
        f'<div class="hero-banner-chip">{html.escape(chip)}</div>' if chip else ""
    )
    st.markdown(
        "".join(
            [
                '<div class="hero-banner">',
                "<div>",
                f'<h1 class="hero-banner-title">{html.escape(title)}</h1>',
                f'<p class="hero-banner-subtitle">{html.escape(subtitle)}</p>',
                "</div>",
                chip_html,
                "</div>",
            ]
        ),
        unsafe_allow_html=True,
    )


def _format_quiet_window(window: str) -> str:
    """Format '6:00 AM – 7:20 AM' cleanly as '6:00 AM to 7:20 AM'."""
    return window.replace("–", "to").replace("  ", " ").strip()


def _summarize_window_stats(matrix: pd.DataFrame, hours: list[int]) -> list[tuple[str, float]]:
    """Compute real weekday/Friday/weekend averages from the weekly matrix."""
    sub = matrix.loc[matrix.index.isin(hours)]
    mon_thu = float(sub[["Monday", "Tuesday", "Wednesday", "Thursday"]].values.mean())
    friday = float(sub["Friday"].values.mean())
    weekend = float(sub[["Saturday", "Sunday"]].values.mean())
    return [
        ("Mon – Thu", mon_thu),
        ("Friday", friday),
        ("Weekend", weekend),
    ]


# -----------------------------------------------------------------------------
# Sidebar Brand & Navigation
# -----------------------------------------------------------------------------
st.sidebar.markdown(
    """
    <div class="sidebar-brand">
      <h2 class="sidebar-brand-title">GymForecaster</h2>
      <span class="sidebar-brand-dot" aria-hidden="true"></span>
    </div>
    """,
    unsafe_allow_html=True,
)

query_page = st.query_params.get("page", "").lower()
page_index_map = {
    "forecast": 0,
    "planner": 1,
    "insights": 2,
    "about": 3,
}
default_nav_idx = page_index_map.get(query_page, 0)

nav_page = st.sidebar.radio(
    "Navigation",
    options=[
        "Live Forecast",
        "Weekly Planner",
        "Insights & Trends",
        "Model & About",
    ],
    index=default_nav_idx,
    label_visibility="collapsed",
)

st.sidebar.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Page 1: Live Forecast
# -----------------------------------------------------------------------------
if nav_page == "Live Forecast":
    # Preserve query params for automated verification & deep links
    init_date = Date(2026, 11, 3)
    if (
        st.query_params.get("scenario") == "sunday"
        or st.query_params.get("sunday") == "1"
    ):
        init_date = Date(2026, 11, 8)

    init_minutes = 1050  # 5:30 PM
    if (
        st.query_params.get("scenario") == "offhours"
        or st.query_params.get("offhours") == "1"
    ):
        init_minutes = 180  # 3:00 AM

    init_holiday = (
        st.query_params.get("scenario") == "holiday"
        or st.query_params.get("holiday") == "1"
    )

    selected_date = st.sidebar.date_input(
        "Date",
        value=init_date,
        help="Choose any date to forecast expected gym crowd.",
    )

    time_minutes = st.sidebar.slider(
        "Time",
        min_value=0,
        max_value=1430,
        value=init_minutes,
        step=10,
        format="%d min",
        help="Adjust target time in 10-minute increments.",
    )
    hour = time_minutes // 60
    minute = time_minutes % 60
    selected_dt = DateTime(
        selected_date.year, selected_date.month, selected_date.day, hour, minute
    )
    time_label = selected_dt.strftime("%I:%M %p").lstrip("0")
    date_label = selected_date.strftime("%a, %d %b %Y").replace(" 0", " ")

    st.sidebar.markdown(
        f'<div class="sidebar-meta-value" style="margin-top:-0.4rem;">{time_label}</div>',
        unsafe_allow_html=True,
    )

    temp_val = st.sidebar.slider(
        "Temperature (°F)",
        min_value=30.0,
        max_value=105.0,
        value=68.0,
        step=1.0,
        help="Expected outdoor temperature in Fahrenheit.",
    )

    semester_option = st.sidebar.selectbox(
        "Semester",
        options=["Active", "Semester Start", "Break"],
        index=0,
        help="Academic calendar phase strongly affects campus gym attendance.",
    )
    is_during_sem = semester_option != "Break"
    is_start_sem = semester_option == "Semester Start"

    is_holiday_flag = st.sidebar.checkbox(
        "Campus / Federal Holiday",
        value=init_holiday,
        help="Flag if campus facilities operate on holiday schedules.",
    )

    # Subtle read-only snapshot matching reference sidebar density
    if hour < 6 or hour >= 23:
        st.sidebar.warning(
            "Off-hours selected. Standard hours are 6:00 AM to 11:00 PM."
        )
    if is_holiday_flag:
        st.sidebar.info("Holiday mode active. Check facility hours before visiting.")

    try:
        with st.spinner("Generating forecast..."):
            pred = predict_single(
                selected_dt,
                temp_val,
                is_holiday_flag,
                is_during_sem,
                is_start_sem,
            )
            day_curve = predict_day_curve(
                selected_date,
                temp_val,
                is_holiday_flag,
                is_during_sem,
                is_start_sem,
                step_minutes=10,
            )
            recommendations = find_visiting_recommendation(day_curve)
            driver_info = compute_prediction_drivers(
                selected_dt,
                temp_val,
                is_holiday_flag,
                is_during_sem,
                is_start_sem,
            )
            _, meta, _ = load_cached_artifacts()
            low_max, med_max = get_crowd_thresholds(meta)

        # 1. Dark Hero Banner
        quiet_label = _format_quiet_window(recommendations["best_window"])
        _render_hero_banner(
            title=f"{pred['level']} crowd at {time_label}",
            subtitle=f"Quietest window: {quiet_label}",
            chip=date_label,
        )

        # 2. Three Colored KPI Cards
        render_kpi_hero(
            count=pred["count"],
            lower=pred["lower"],
            upper=pred["upper"],
            level=pred["level"],
            badge_class=pred["badge_class"],
            color=pred["color"],
            description=pred["description"],
            pct_of_peak=pred["pct_of_peak"],
        )

        # 3. Full-Width 24-Hour Timeline Card
        with st.container(border=True):
            st.markdown(
                "".join(
                    [
                        '<div class="card-header-row">',
                        '<h3 class="card-title">24-hour timeline</h3>',
                        '<div class="card-legend-inline">',
                        '<span class="legend-chip"><span class="legend-swatch-line"></span>Forecast</span>',
                        '<span class="legend-chip"><span class="legend-swatch-band"></span>80% band</span>',
                        '<span class="legend-chip"><span class="legend-swatch-dot"></span>Selected</span>',
                        "</div></div>",
                    ]
                ),
                unsafe_allow_html=True,
            )
            render_daily_forecast_chart(day_curve, selected_dt, recommendations)

        st.markdown('<div class="section-spacer"></div>', unsafe_allow_html=True)

        # 4. Bottom Two-Column Row (Gauge Card + Best Times Today Card)
        col_gauge, col_best = st.columns([1.0, 1.08], gap="medium")
        with col_gauge:
            render_peak_gauge(
                count=pred["count"],
                color=pred["color"],
                level=pred["level"],
                low_max=low_max,
                med_max=med_max,
            )
        with col_best:
            render_best_times_card(day_curve, limit=3)

        # 5. Secondary Explainability Panel (cleanly collapsed below the fold)
        with st.expander("What's driving this prediction?", expanded=False):
            st.markdown(
                f"""
                <div class="peak-note-banner">
                  <b>Peak rush window:</b> {html.escape(recommendations["peak_window"])}
                  (~{recommendations["peak_count"]:.0f} people).
                  &nbsp;&middot;&nbsp;
                  <b>Quietest average:</b> ~{recommendations["best_avg_crowd"]:.0f} people
                  during {html.escape(quiet_label)}.
                </div>
                """,
                unsafe_allow_html=True,
            )
            render_prediction_drivers(driver_info)

    except Exception as exc:
        st.error(f"Unable to generate prediction: {exc}")
        st.info(
            "Verify that trained model artifacts exist in `models/` by running `make tune`."
        )


# -----------------------------------------------------------------------------
# Page 2: Weekly Planner
# -----------------------------------------------------------------------------
elif nav_page == "Weekly Planner":
    week_ref_date = st.sidebar.date_input(
        "Reference Date",
        value=Date(2026, 11, 3),
        help="Select any day within the week you want to plan.",
    )
    plan_temp = st.sidebar.slider(
        "Average Temp (°F)",
        min_value=30.0,
        max_value=105.0,
        value=68.0,
        step=1.0,
    )
    plan_semester = st.sidebar.selectbox(
        "Semester",
        options=["Active", "Break"],
        index=0,
    )
    is_during_plan = plan_semester == "Active"

    _render_hero_banner(
        title="Weekly workout planner",
        subtitle="Hourly crowd density across all 7 days to spot quiet slots fast",
        chip=f"{plan_temp:.0f} °F · {plan_semester}",
    )

    try:
        with st.spinner("Generating weekly forecast matrix..."):
            matrix = predict_weekly_matrix(
                reference_date=week_ref_date,
                temperature=plan_temp,
                is_during_semester=is_during_plan,
                is_start_of_semester=False,
            )

        with st.container(border=True):
            st.markdown(
                "".join(
                    [
                        '<div class="card-header-row">',
                        '<h3 class="card-title">Hourly crowd matrix</h3>',
                        '<div class="card-legend-inline">',
                        "<span>Lighter = quieter</span><span>&middot;</span><span>Darker = busier</span>",
                        "</div></div>",
                    ]
                ),
                unsafe_allow_html=True,
            )
            render_weekly_heatmap_chart(matrix)

        st.markdown('<div class="section-spacer"></div>', unsafe_allow_html=True)

        windows = [
            (
                "Early bird",
                "6:00 AM to 9:00 AM",
                "surface-card--sage",
                _summarize_window_stats(matrix, [6, 7, 8]),
            ),
            (
                "Midday lull",
                "1:00 PM to 3:00 PM",
                "surface-card--butter",
                _summarize_window_stats(matrix, [13, 14, 15]),
            ),
            (
                "Evening window",
                "5:00 PM to 8:00 PM",
                "surface-card--coral",
                _summarize_window_stats(matrix, [17, 18, 19]),
            ),
        ]

        cols = st.columns(3, gap="medium")
        for col, (title, span, variant, stats) in zip(cols, windows, strict=True):
            items_html = "".join(
                f"<li><b>{lbl}:</b> ~{val:.0f} people avg</li>" for lbl, val in stats
            )
            with col:
                st.markdown(
                    f"""
                    <div class="surface-card {variant}">
                      <h4 class="summary-card-title">{html.escape(title)}</h4>
                      <p class="summary-card-desc">{html.escape(span)}</p>
                      <ul class="summary-card-list">{items_html}</ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    except Exception as exc:
        st.error(f"Error computing weekly planner: {exc}")


# -----------------------------------------------------------------------------
# Page 3: Insights & Trends
# -----------------------------------------------------------------------------
elif nav_page == "Insights & Trends":
    _render_hero_banner(
        title="Insights & trends",
        subtitle="Patterns from 62,184 historical gym readings across 19 months",
        chip="10-min cadence",
    )

    try:
        with st.spinner("Loading historical aggregates..."):
            eda_data = load_cached_eda_data()

        tab1, tab2, tab3 = st.tabs(
            [
                "Hourly & Weekly Cycles",
                "Academic & Weather Factors",
                "Feature Importance",
            ]
        )

        with tab1:
            with st.container(border=True):
                st.markdown(
                    '<h3 class="card-title">Hourly dynamics: weekdays vs weekends</h3>',
                    unsafe_allow_html=True,
                )
                st.caption(
                    "Weekday attendance surges toward an evening peak around 6:00 PM, while weekend demand stays lower and flatter."
                )
                render_hourly_weekday_weekend_chart(eda_data["hourly_split"])

            st.markdown('<div class="section-spacer"></div>', unsafe_allow_html=True)

            with st.container(border=True):
                st.markdown(
                    '<h3 class="card-title">Day-of-week attendance profile</h3>',
                    unsafe_allow_html=True,
                )
                st.caption(
                    "Mid-week days carry the heaviest average load; Fridays soften and weekends remain the quietest."
                )
                render_day_of_week_chart(eda_data["dow_summary"])

        with tab2:
            col_sem, col_temp = st.columns(2, gap="medium")
            with col_sem:
                with st.container(border=True):
                    st.markdown(
                        '<h3 class="card-title">Semester in-session effect</h3>',
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        "Average occupancy rises steeply when classes are in session compared to academic breaks."
                    )
                    render_semester_comparison_chart(eda_data["sem_summary"])

            with col_temp:
                with st.container(border=True):
                    st.markdown(
                        '<h3 class="card-title">Temperature vs occupancy</h3>',
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        "Sampled historical readings colored by hour of day (deterministic 800-row sample)."
                    )
                    render_temperature_scatter_chart(eda_data["temp_sample"])

        with tab3:
            with st.container(border=True):
                st.markdown(
                    '<h3 class="card-title">SHAP feature importance ranking</h3>',
                    unsafe_allow_html=True,
                )
                st.caption(
                    "Time-of-day dominates Forecast decisions, followed by semester status and day of week."
                )
                shap_path = PROJECT_ROOT / "models" / "validation_shap_importance.csv"
                if shap_path.is_file():
                    shap_df = pd.read_csv(shap_path).head(10)
                    st.dataframe(
                        shap_df,
                        column_config={
                            "feature": "Encoded Feature Name",
                            "mean_absolute_shap": st.column_config.NumberColumn(
                                "Mean |SHAP| Impact", format="%.3f"
                            ),
                        },
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.info("Feature importance artifact not found.")

    except Exception as exc:
        st.error(f"Error loading EDA insights: {exc}")


# -----------------------------------------------------------------------------
# Page 4: Model & About
# -----------------------------------------------------------------------------
elif nav_page == "Model & About":
    _render_hero_banner(
        title="Model & methodology",
        subtitle="Evaluation metrics, chronological discipline, and honest limitations",
        chip="Random Forest",
    )

    st.markdown(
        "".join(
            [
                '<div class="kpi-grid-4">',
                '<div class="kpi-card kpi-card--sage">',
                '<div class="kpi-label">Final Test MAE</div>',
                '<div class="kpi-value">11.98</div>',
                '<div class="kpi-subtext">people average error</div></div>',
                '<div class="kpi-card kpi-card--butter">',
                '<div class="kpi-label">Test RMSE</div>',
                '<div class="kpi-value">16.65</div>',
                '<div class="kpi-subtext">penalizes larger misses</div></div>',
                '<div class="kpi-card kpi-card--coral">',
                '<div class="kpi-label">Test R² Score</div>',
                '<div class="kpi-value">-0.356</div>',
                '<div class="kpi-subtext">late-period crowd shift</div></div>',
                '<div class="kpi-card kpi-card--sky">',
                '<div class="kpi-label">Test SMAPE</div>',
                '<div class="kpi-value">93.0%</div>',
                '<div class="kpi-subtext">symmetric % error</div></div>',
                "</div>",
            ]
        ),
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.05, 0.95], gap="medium")

    with col_left:
        st.markdown(
            "".join(
                [
                    '<div class="surface-card">',
                    '<h3 class="summary-card-title">Dataset &amp; pipeline summary</h3>',
                    '<ul class="summary-card-list" style="margin-top:0.55rem;">',
                    "<li><b>Source:</b> OpenML dataset 43752 (<i>Crowdedness at the Campus Gym</i>), 62,184 rows at 10-minute intervals.</li>",
                    "<li><b>Time span:</b> August 2015 through March 2017 (~19 months) at one university fitness center.</li>",
                    "<li><b>Chronological split:</b> 70% train / 15% validation / 15% test with no random shuffling and no leakage.</li>",
                    "<li><b>Single test evaluation:</b> Held-out test partition (9,328 rows) evaluated exactly once after tuning.</li>",
                    "<li><b>Model:</b> Tuned scikit-learn <code>RandomForestRegressor</code> inside a full preprocessing pipeline with cyclical time features and empirical 80% prediction bands.</li>",
                    "</ul></div>",
                ]
            ),
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown(
            "".join(
                [
                    '<div class="surface-card surface-card--butter">',
                    '<h3 class="summary-card-title">Honest limitations</h3>',
                    '<ul class="summary-card-list" style="margin-top:0.55rem;">',
                    "<li><b>Single facility:</b> Trained on one campus gym; requires recalibration for other locations.</li>",
                    "<li><b>Unobserved events:</b> Does not know about exams, athletic games, closures, or campus events.</li>",
                    "<li><b>Distribution shift:</b> Later months show softer evening attendance than earlier training semesters.</li>",
                    "<li><b>Empirical bands:</b> The 80% prediction range uses out-of-sample residual quantiles rather than parametric guarantees.</li>",
                    "</ul></div>",
                ]
            ),
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-spacer"></div>', unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown(
            '<h3 class="card-title">Scenario comparison: Forecast vs Nowcast</h3>',
            unsafe_allow_html=True,
        )
        comparison_data = {
            "Scenario": [
                "Scenario A: Forecast (This App)",
                "Scenario B: Nowcast (With Live Lags)",
            ],
            "Inputs Available": [
                "Calendar, clock time, semester flags, temperature forecast",
                "Calendar + 10m/30m/60m lags + 1-day/1-week lags + rolling means",
            ],
            "Validation MAE": ["17.28 people", "3.47 people"],
            "Validation R²": ["-0.974", "+0.901"],
            "Use Case": [
                "Planning a workout ahead of time",
                "Real-time monitoring when live sensors exist",
            ],
        }
        st.table(pd.DataFrame(comparison_data))

    st.markdown(
        """
        <div class="info-callout">
          <b>Key takeaway:</b> Recent sensor lags cut validation error dramatically,
          but future workout planning cannot see future sensor readings — so this app uses
          the leakage-free <b>Forecast</b> scenario exclusively.
        </div>
        """,
        unsafe_allow_html=True,
    )
