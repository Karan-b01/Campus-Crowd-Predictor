"""Hero KPI card component matching the GymForecaster reference design."""

from __future__ import annotations

import html

import streamlit as st


def render_kpi_hero(
    count: float,
    lower: float,
    upper: float,
    level: str,
    badge_class: str,
    color: str,
    description: str,
    pct_of_peak: float,
) -> None:
    """Render the three neo-brutalist forecast KPI cards in one crisp row."""
    del badge_class, color  # Visual theme is driven by semantic level class

    level_clean = level.strip().title()
    if level_clean == "Low":
        level_variant = "kpi-card--sage"
        short_desc = "Plenty of open equipment and space"
    elif level_clean == "Medium":
        level_variant = "kpi-card--butter"
        short_desc = "Popular stations may have brief waits"
    else:
        level_variant = "kpi-card--coral"
        short_desc = "Expect waits for benches and racks"

    # Keep caller description available when customized; otherwise concise copy
    note_first = short_desc if description else short_desc

    st.markdown(
        "\n".join(
            [
                '<div class="kpi-grid">',
                f'<div class="kpi-card {level_variant}">',
                '<div class="kpi-label">Crowd level</div>',
                f'<div class="kpi-value">{html.escape(level_clean)}</div>',
                f'<div class="kpi-subtext">{html.escape(note_first)}</div>',
                "</div>",
                '<div class="kpi-card kpi-card--butter">',
                '<div class="kpi-label">Predicted crowd</div>',
                f'<div class="kpi-value">{int(round(count))} people</div>',
                f'<div class="kpi-subtext">{pct_of_peak:.1f}% of typical peak</div>',
                "</div>",
                '<div class="kpi-card kpi-card--sky">',
                '<div class="kpi-label">Likely range</div>',
                f'<div class="kpi-value">{int(round(lower))} to {int(round(upper))}</div>',
                '<div class="kpi-subtext">80% prediction band</div>',
                "</div>",
                "</div>",
            ]
        ),
        unsafe_allow_html=True,
    )
