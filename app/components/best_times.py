"""Best times today card component (sage green container + white pill rows)."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

try:
    from app.utils import CLOSE_HOUR, OPEN_HOUR
except (ImportError, ModuleNotFoundError):
    from utils import CLOSE_HOUR, OPEN_HOUR


def _select_best_hourly_slots(day_df: pd.DataFrame, limit: int = 3) -> list[dict]:
    """Select the quietest distinct hourly operating-hour slots from day_df."""
    operating = day_df[
        (day_df["hour"] >= OPEN_HOUR) & (day_df["hour"] <= CLOSE_HOUR)
    ].copy()
    if operating.empty:
        operating = day_df.copy()

    # Keep whole-hour entries so slots read cleanly (e.g., 6:00 AM, 7:00 AM, 8:00 AM)
    hourly = operating[operating["datetime"].dt.minute == 0].copy()
    if len(hourly) < limit:
        hourly = operating.copy()

    best_rows = hourly.nsmallest(limit, ["count", "hour"]).sort_values("hour")
    slots = []
    for _, row in best_rows.iterrows():
        level = str(row["level"]).strip().title()
        slots.append(
            {
                "time_label": str(row["time_ampm"]),
                "level": level,
                "level_slug": level.lower(),
                "count": int(round(float(row["count"]))),
            }
        )
    return slots


def render_best_times_card(day_df: pd.DataFrame, limit: int = 3) -> None:
    """Render the sage-green 'Best times today' card with stacked white pills."""
    slots = _select_best_hourly_slots(day_df, limit=limit)

    pills_html = []
    for slot in slots:
        pills_html.append(
            "".join(
                [
                    '<div class="best-time-pill">',
                    f'<span class="best-time-label">{html.escape(slot["time_label"])}</span>',
                    '<span class="best-time-right">',
                    f'<span class="best-time-count">~{slot["count"]} ppl</span>',
                    f'<span class="best-time-level best-time-level--{slot["level_slug"]}">{html.escape(slot["level"])}</span>',
                    "</span>",
                    "</div>",
                ]
            )
        )

    card_html = (
        '<div class="best-times-card">'
        '<div class="card-title">Best times today</div>'
        '<div class="best-times-list">'
        f"{''.join(pills_html)}"
        "</div></div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)

