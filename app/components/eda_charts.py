"""Interactive Plotly charts for the Insights & Trends dashboard page."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

FONT_FAMILY = "Bricolage Grotesque, system-ui, -apple-system, sans-serif"
INK = "#1d2b36"
INK_MUTED = "#5d6e7b"
SAGE = "#b8d0be"
CORAL = "#df6c4f"
CORAL_SOFT = "#eeae94"
BUTTER = "#f1d690"
SKY = "#c1d2df"


def _base_layout(height: int = 340) -> dict:
    return dict(
        height=height,
        margin=dict(l=42, r=24, t=26, b=38),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_FAMILY, color=INK, size=12),
        hoverlabel=dict(
            bgcolor="#ffffff",
            bordercolor=INK,
            font=dict(family=FONT_FAMILY, size=12, color=INK),
        ),
    )


def render_hourly_weekday_weekend_chart(hourly_df: pd.DataFrame) -> None:
    """Render weekday vs weekend hourly curves in the editorial palette."""
    fig = go.Figure()

    weekday_data = hourly_df[hourly_df["is_weekend"] == 0].sort_values("hour")
    weekend_data = hourly_df[hourly_df["is_weekend"] == 1].sort_values("hour")

    fig.add_trace(
        go.Scatter(
            x=weekday_data["hour"],
            y=weekday_data["mean"],
            mode="lines+markers",
            name="Weekday (Mon–Fri)",
            line=dict(color=INK, width=3.2),
            marker=dict(size=7, color=INK, line=dict(color="#ffffff", width=1.5)),
            hovertemplate="<b>Weekday</b> %{x}:00<br>Mean: <b>%{y:.1f} people</b><extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=weekend_data["hour"],
            y=weekend_data["mean"],
            mode="lines+markers",
            name="Weekend (Sat–Sun)",
            line=dict(color=CORAL, width=3, dash="dot"),
            marker=dict(size=7, color=CORAL_SOFT, line=dict(color=INK, width=1.5)),
            hovertemplate="<b>Weekend</b> %{x}:00<br>Mean: <b>%{y:.1f} people</b><extra></extra>",
        )
    )

    peak_18 = weekday_data[weekday_data["hour"] == 18]["mean"].values
    if len(peak_18):
        fig.add_annotation(
            x=18,
            y=float(peak_18[0]),
            text=f"Weekday peak: 6 PM (~{float(peak_18[0]):.0f})",
            showarrow=True,
            arrowhead=2,
            arrowcolor=INK,
            ax=-50,
            ay=-28,
            font=dict(size=11, color=INK, family=FONT_FAMILY),
            bgcolor=BUTTER,
            bordercolor=INK,
            borderwidth=1.5,
            borderpad=4,
        )

    fig.update_layout(
        **_base_layout(340),
        xaxis=dict(
            title="Hour of Day (24-Hour)",
            dtick=2,
            showgrid=False,
            showline=True,
            linecolor=INK,
            linewidth=1.5,
            tickfont=dict(color=INK_MUTED),
        ),
        yaxis=dict(
            title="Average Crowd (People)",
            showgrid=True,
            gridcolor="rgba(29, 43, 54, 0.08)",
            showline=True,
            linecolor=INK,
            linewidth=1.5,
            tickfont=dict(color=INK_MUTED),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(255,255,255,0.85)",
        ),
    )

    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def render_day_of_week_chart(dow_df: pd.DataFrame) -> None:
    """Render average crowd count across days of the week."""
    colors = [SAGE] * 5 + [SKY, SKY]

    fig = go.Figure(
        go.Bar(
            x=dow_df["day_name"],
            y=dow_df["mean"],
            marker=dict(color=colors, line=dict(color=INK, width=1.8)),
            text=[f"{v:.1f}" for v in dow_df["mean"]],
            textposition="outside",
            textfont=dict(color=INK, size=11.5, family=FONT_FAMILY),
            hovertemplate="<b>%{x}</b><br>Average: <b>%{y:.1f} people</b><extra></extra>",
        )
    )

    fig.update_layout(
        **_base_layout(315),
        xaxis=dict(
            title="Day of Week",
            showgrid=False,
            showline=True,
            linecolor=INK,
            linewidth=1.5,
        ),
        yaxis=dict(
            title="Mean People",
            showgrid=True,
            gridcolor="rgba(29, 43, 54, 0.08)",
            showline=True,
            linecolor=INK,
            linewidth=1.5,
            range=[0, float(dow_df["mean"].max()) * 1.18],
            tickfont=dict(color=INK_MUTED),
        ),
    )

    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def render_semester_comparison_chart(sem_df: pd.DataFrame) -> None:
    """Render bar chart comparing during-semester vs outside-semester crowd."""
    labels = ["Academic Break", "During Semester"]
    values = sem_df["mean"].tolist()

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker=dict(color=[SKY, CORAL_SOFT], line=dict(color=INK, width=1.8)),
            text=[f"{v:.1f} people" for v in values],
            textposition="outside",
            textfont=dict(color=INK, size=11.5, family=FONT_FAMILY),
            width=0.48,
            hovertemplate="<b>%{x}</b>: <b>%{y:.1f} people</b><extra></extra>",
        )
    )

    fig.update_layout(
        **_base_layout(315),
        xaxis=dict(showgrid=False, showline=True, linecolor=INK, linewidth=1.5),
        yaxis=dict(
            title="Mean People",
            showgrid=True,
            gridcolor="rgba(29, 43, 54, 0.08)",
            showline=True,
            linecolor=INK,
            linewidth=1.5,
            range=[0, max(values) * 1.2],
            tickfont=dict(color=INK_MUTED),
        ),
    )

    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def render_temperature_scatter_chart(sample_df: pd.DataFrame) -> None:
    """Render scatter plot of temperature versus occupancy."""
    fig = px.scatter(
        sample_df,
        x="temperature",
        y="number_people",
        color="hour",
        color_continuous_scale=[[0.0, SKY], [0.4, SAGE], [0.7, BUTTER], [1.0, CORAL]],
        labels={
            "temperature": "Recorded Temperature (°F)",
            "number_people": "Observed Crowd (People)",
            "hour": "Hour",
        },
        opacity=0.72,
    )
    fig.update_traces(marker=dict(size=6, line=dict(color=INK, width=0.5)))

    fig.update_layout(
        **_base_layout(315),
        xaxis=dict(
            showgrid=True,
            gridcolor="rgba(29, 43, 54, 0.08)",
            showline=True,
            linecolor=INK,
            linewidth=1.5,
            tickfont=dict(color=INK_MUTED),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(29, 43, 54, 0.08)",
            showline=True,
            linecolor=INK,
            linewidth=1.5,
            tickfont=dict(color=INK_MUTED),
        ),
    )

    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
