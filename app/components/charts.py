"""Plotly visualization components for the daily timeline and weekly planner."""

from __future__ import annotations

from datetime import datetime as DateTime
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

FONT_FAMILY = "Bricolage Grotesque, system-ui, -apple-system, sans-serif"
INK = "#1d2b36"
INK_MUTED = "#5d6e7b"
CORAL_DOT = "#df6c4f"
BAND_FILL = "rgba(193, 210, 223, 0.52)"


def render_daily_forecast_chart(
    day_df: pd.DataFrame,
    selected_dt: DateTime | pd.Timestamp,
    recommendations: dict[str, Any],
) -> None:
    """Render the clean 24-hour crowd timeline matching the reference aesthetic."""
    del recommendations  # Quietest window is already highlighted in banner & card

    fig = go.Figure()

    # 1. Shaded 80% prediction band (powder blue)
    fig.add_trace(
        go.Scatter(
            x=day_df["datetime"],
            y=day_df["upper"],
            mode="lines",
            line=dict(width=0),
            hoverinfo="skip",
            showlegend=False,
            name="Upper Bound",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=day_df["datetime"],
            y=day_df["lower"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=BAND_FILL,
            hoverinfo="skip",
            showlegend=False,
            name="80% Prediction Band",
        )
    )

    # 2. Primary predicted occupancy line (crisp navy ink)
    fig.add_trace(
        go.Scatter(
            x=day_df["datetime"],
            y=day_df["count"],
            mode="lines",
            line=dict(color=INK, width=3.2, shape="linear"),
            name="Predicted crowd",
            showlegend=False,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Forecast: <b>%{y:.0f} people</b><br>"
                "80% range: %{customdata[1]:.0f} to %{customdata[2]:.0f}<br>"
                "Level: %{customdata[3]}<extra></extra>"
            ),
            customdata=np.stack(
                (
                    day_df["time_ampm"],
                    day_df["lower"],
                    day_df["upper"],
                    day_df["level"],
                ),
                axis=-1,
            ),
        )
    )

    # 3. Selected moment coral dot marker
    time_diffs = (day_df["datetime"] - pd.Timestamp(selected_dt)).abs()
    closest_idx = time_diffs.idxmin()
    selected_row = day_df.loc[closest_idx]

    fig.add_trace(
        go.Scatter(
            x=[selected_row["datetime"]],
            y=[selected_row["count"]],
            mode="markers",
            marker=dict(
                color=CORAL_DOT,
                size=15,
                line=dict(color=INK, width=2),
                symbol="circle",
            ),
            name="Selected time",
            showlegend=False,
            hovertemplate=(
                "<b>Selected: %{customdata[0]}</b><br>"
                "Forecast: <b>%{y:.0f} people</b><extra></extra>"
            ),
            customdata=[[selected_row["time_ampm"]]],
        )
    )

    # Clean y-axis upper bound aligned to neat tens
    max_y = max(70.0, float(day_df["upper"].max()) * 1.08)
    y_ceil = float(np.ceil(max_y / 10.0) * 10.0)

    # Build clean 3-hour x ticks including ending 12 AM
    day_start = pd.Timestamp(day_df["datetime"].iloc[0]).normalize()
    day_end = day_start + pd.Timedelta(hours=24)
    tick_vals = [day_start + pd.Timedelta(hours=h) for h in range(0, 25, 3)]
    tick_text = [
        "12 AM",
        "3 AM",
        "6 AM",
        "9 AM",
        "12 PM",
        "3 PM",
        "6 PM",
        "9 PM",
        "12 AM",
    ]

    fig.update_layout(
        height=275,
        margin=dict(l=38, r=20, t=12, b=34),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#ffffff",
            bordercolor=INK,
            font=dict(family=FONT_FAMILY, size=12, color=INK),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_FAMILY, color=INK, size=12),
        xaxis=dict(
            range=[day_start, day_end],
            tickvals=tick_vals,
            ticktext=tick_text,
            showgrid=False,
            showline=True,
            linecolor=INK,
            linewidth=1.5,
            ticks="outside",
            ticklen=4,
            tickcolor=INK,
            tickfont=dict(size=11.5, color=INK_MUTED, family=FONT_FAMILY),
            zeroline=False,
        ),
        yaxis=dict(
            range=[0, y_ceil],
            dtick=10,
            showgrid=True,
            gridcolor="rgba(29, 43, 54, 0.08)",
            showline=True,
            linecolor=INK,
            linewidth=1.5,
            ticks="outside",
            ticklen=4,
            tickcolor=INK,
            tickfont=dict(size=11.5, color=INK_MUTED, family=FONT_FAMILY),
            zeroline=False,
        ),
    )

    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def render_weekly_heatmap_chart(pivot_df: pd.DataFrame) -> None:
    """Render the weekly hour-by-day heatmap using the cohesive editorial palette."""
    colors = [
        [0.0, "#eef5ef"],
        [0.28, "#b8d0be"],
        [0.55, "#f1d690"],
        [0.80, "#eeae94"],
        [1.0, "#d96f52"],
    ]

    y_labels = [f"{h:02d}:00" for h in pivot_df.index]

    fig = go.Figure(
        data=go.Heatmap(
            z=pivot_df.values,
            x=pivot_df.columns,
            y=y_labels,
            colorscale=colors,
            xgap=2,
            ygap=2,
            colorbar=dict(
                title=dict(text="People", side="top", font=dict(color=INK, size=12)),
                thickness=14,
                len=0.86,
                outlinecolor=INK,
                outlinewidth=1.5,
                tickfont=dict(size=11, color=INK_MUTED, family=FONT_FAMILY),
            ),
            hovertemplate=(
                "<b>%{x}</b> at <b>%{y}</b><br>"
                "Forecast: <b>%{z:.1f} people</b><extra></extra>"
            ),
        )
    )

    fig.update_layout(
        height=510,
        margin=dict(l=52, r=36, t=34, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_FAMILY, color=INK),
        hoverlabel=dict(
            bgcolor="#ffffff",
            bordercolor=INK,
            font=dict(family=FONT_FAMILY, size=12, color=INK),
        ),
        xaxis=dict(
            side="top",
            tickfont=dict(size=12, color=INK, family=FONT_FAMILY),
            showgrid=False,
            ticks="",
        ),
        yaxis=dict(
            autorange="reversed",
            tickfont=dict(size=11, color=INK_MUTED, family=FONT_FAMILY),
            showgrid=False,
            ticks="",
        ),
    )

    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
