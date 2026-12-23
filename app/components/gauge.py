"""Custom neo-brutalist SVG arc gauge comparing forecast crowd to peak."""

from __future__ import annotations

import math

import streamlit as st

try:
    from app.utils import (
        DEFAULT_LOW_THRESHOLD,
        DEFAULT_MEDIUM_THRESHOLD,
        GYM_TYPICAL_PEAK,
    )
except (ImportError, ModuleNotFoundError):
    from utils import (
        DEFAULT_LOW_THRESHOLD,
        DEFAULT_MEDIUM_THRESHOLD,
        GYM_TYPICAL_PEAK,
    )


def _polar(cx: float, cy: float, radius: float, angle_deg: float) -> tuple[float, float]:
    """Convert polar angle (180=left, 90=top, 0=right) to SVG coordinates."""
    rad = math.radians(angle_deg)
    return cx + radius * math.cos(rad), cy - radius * math.sin(rad)


def _donut_slice_path(
    cx: float,
    cy: float,
    outer_r: float,
    inner_r: float,
    start_deg: float,
    end_deg: float,
) -> str:
    """Build SVG path for a semi-circular donut wedge from start_deg to end_deg."""
    ox1, oy1 = _polar(cx, cy, outer_r, start_deg)
    ox2, oy2 = _polar(cx, cy, outer_r, end_deg)
    ix2, iy2 = _polar(cx, cy, inner_r, end_deg)
    ix1, iy1 = _polar(cx, cy, inner_r, start_deg)
    return (
        f"M {ox1:.2f} {oy1:.2f} "
        f"A {outer_r:.2f} {outer_r:.2f} 0 0 1 {ox2:.2f} {oy2:.2f} "
        f"L {ix2:.2f} {iy2:.2f} "
        f"A {inner_r:.2f} {inner_r:.2f} 0 0 0 {ix1:.2f} {iy1:.2f} Z"
    )


def render_peak_gauge(
    count: float,
    color: str,
    level: str,
    low_max: float = DEFAULT_LOW_THRESHOLD,
    med_max: float = DEFAULT_MEDIUM_THRESHOLD,
) -> None:
    """Render a crisp 3-zone SVG semi-circular arc gauge matching the reference."""
    del color, level  # Palette colors match the editorial design system

    cx, cy = 150.0, 132.0
    outer_r, inner_r = 104.0, 68.0

    # Keep thresholds visually balanced while staying mathematically exact
    max_gauge = max(64.0, float(med_max) * 1.48, float(count) * 1.08)

    frac_low = max(0.05, min(0.85, float(low_max) / max_gauge))
    frac_med = max(frac_low + 0.05, min(0.95, float(med_max) / max_gauge))
    frac_val = max(0.0, min(1.0, float(count) / max_gauge))

    ang_start = 180.0
    ang_low_end = 180.0 - 180.0 * frac_low
    ang_med_end = 180.0 - 180.0 * frac_med
    ang_end = 0.0

    # Needle rotates from straight up (0deg): -90deg is 0, +90deg is max_gauge
    needle_rot = -90.0 + 180.0 * frac_val

    path_low = _donut_slice_path(cx, cy, outer_r, inner_r, ang_start, ang_low_end)
    path_med = _donut_slice_path(cx, cy, outer_r, inner_r, ang_low_end, ang_med_end)
    path_high = _donut_slice_path(cx, cy, outer_r, inner_r, ang_med_end, ang_end)

    display_num = int(round(count))

    gauge_html = "\n".join(
        [
            '<div class="gauge-card">',
            '<div class="card-title">Relative to peak</div>',
            '<div class="gauge-svg-wrap">',
            f'<svg class="gauge-svg" viewBox="0 0 300 156" role="img" aria-label="Predicted crowd {display_num} people out of typical peak {int(GYM_TYPICAL_PEAK)}">',
            f'<path class="gauge-segment" d="{path_low}" fill="#b8d0be" stroke="#1d2b36" stroke-width="2.2" stroke-linejoin="round" />',
            f'<path class="gauge-segment" d="{path_med}" fill="#f1d690" stroke="#1d2b36" stroke-width="2.2" stroke-linejoin="round" />',
            f'<path class="gauge-segment" d="{path_high}" fill="#eeae94" stroke="#1d2b36" stroke-width="2.2" stroke-linejoin="round" />',
            f'<g class="gauge-needle" style="transform: rotate({needle_rot:.2f}deg);">',
            '<rect x="146.5" y="18" width="7" height="58" rx="3.5" fill="#1d2b36" stroke="#ffffff" stroke-width="1.2" />',
            "</g>",
            f'<text class="gauge-value-text" x="150" y="128" text-anchor="middle">{display_num}</text>',
            "</svg>",
            "</div>",
            '<div class="gauge-caption-row">',
            f'<span class="gauge-zone-pill"><span class="gauge-zone-dot" style="background:#b8d0be;"></span>0–{int(low_max)}</span>',
            f'<span class="gauge-zone-pill"><span class="gauge-zone-dot" style="background:#f1d690;"></span>{int(low_max) + 1}–{int(med_max)}</span>',
            f'<span class="gauge-zone-pill"><span class="gauge-zone-dot" style="background:#eeae94;"></span>&gt;{int(med_max)}</span>',
            f"<span>Peak ~{int(GYM_TYPICAL_PEAK)}</span>",
            "</div>",
            "</div>",
        ]
    )
    st.markdown(gauge_html, unsafe_allow_html=True)
