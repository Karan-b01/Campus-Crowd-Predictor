"""Component explaining the drivers behind a single prediction."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st

FONT_FAMILY = "Bricolage Grotesque, system-ui, -apple-system, sans-serif"
INK = "#1d2b36"
INK_MUTED = "#5d6e7b"


def render_prediction_drivers(driver_info: dict[str, Any]) -> None:
    """Render the compact driver breakdown card and global SHAP bar chart."""
    col_local, col_global = st.columns([1.1, 0.9], gap="medium")

    with col_local:
        st.markdown(
            '<div style="font-size:0.86rem;font-weight:600;color:#5d6e7b;margin-bottom:0.55rem;">'
            "Local sensitivity relative to baseline conditions</div>",
            unsafe_allow_html=True,
        )

        time_delta = driver_info.get("time_delta", 0.0)
        sem_delta = driver_info.get("sem_delta", 0.0)
        dow_delta = driver_info.get("dow_delta", 0.0)
        temp_delta = driver_info.get("temp_delta", 0.0)

        def _format_impact(val: float) -> str:
            sign = "+" if val > 0 else ""
            cls = (
                "driver-impact-pos"
                if val > 0.5
                else ("driver-impact-neg" if val < -0.5 else "driver-impact-neutral")
            )
            return f'<span class="driver-impact {cls}">{sign}{val:.1f} people</span>'

        st.markdown(
            "".join(
                [
                    '<div class="drivers-container">',
                    '<div class="driver-row">',
                    '<span class="driver-name"><b>Time of day</b> (vs daily mean)</span>',
                    _format_impact(time_delta),
                    "</div>",
                    '<div class="driver-row">',
                    '<span class="driver-name"><b>Semester status</b> (classes in session)</span>',
                    _format_impact(sem_delta),
                    "</div>",
                    '<div class="driver-row">',
                    '<span class="driver-name"><b>Day of week</b> (vs Sunday baseline)</span>',
                    _format_impact(dow_delta),
                    "</div>",
                    '<div class="driver-row">',
                    '<span class="driver-name"><b>Temperature</b> (vs 65°F standard)</span>',
                    _format_impact(temp_delta),
                    "</div>",
                    "</div>",
                ]
            ),
            unsafe_allow_html=True,
        )

    with col_global:
        top_shap = driver_info.get("top_shap", [])
        if top_shap:
            st.markdown(
                '<div style="font-size:0.86rem;font-weight:600;color:#5d6e7b;margin-bottom:0.55rem;">'
                "Global model reliance (mean absolute SHAP)</div>",
                unsafe_allow_html=True,
            )

            features = [item["feature"] for item in reversed(top_shap)]
            importances = [item["importance"] for item in reversed(top_shap)]

            fig = go.Figure(
                go.Bar(
                    x=importances,
                    y=features,
                    orientation="h",
                    marker=dict(
                        color="#b8d0be",
                        line=dict(color=INK, width=1.6),
                    ),
                    text=[f"{v:.1f}" for v in importances],
                    textposition="outside",
                    textfont=dict(size=11, color=INK, family=FONT_FAMILY),
                    hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.2f}<extra></extra>",
                )
            )
            fig.update_layout(
                height=195,
                margin=dict(l=8, r=32, t=8, b=28),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(size=11, color=INK, family=FONT_FAMILY),
                xaxis=dict(
                    title="Impact (SHAP)",
                    showgrid=True,
                    gridcolor="rgba(29, 43, 54, 0.08)",
                    showline=True,
                    linecolor=INK,
                    tickfont=dict(color=INK_MUTED, size=10.5),
                ),
                yaxis=dict(
                    showgrid=False,
                    tickfont=dict(color=INK, size=11),
                ),
            )
            st.plotly_chart(
                fig, width="stretch", config={"displayModeBar": False}
            )
        else:
            st.info("Global SHAP summary metrics loaded from validation artifacts.")
