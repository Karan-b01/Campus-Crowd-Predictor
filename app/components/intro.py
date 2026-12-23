"""One-time animated neo-brutalist intro curtain for the legacy Streamlit app."""

from __future__ import annotations

import streamlit as st

INTRO_HTML = (
    "<style>"
    ".gi{position:fixed;inset:0;z-index:1000000;background:#f7f0e2;color:#1d2b36;"
    "display:flex;align-items:center;justify-content:center;padding:24px;"
    "animation:gi-out .75s 3.6s cubic-bezier(.7,0,.2,1) forwards}"
    ".gi-card{background:#fff;border:3px solid #1d2b36;border-radius:22px;"
    "box-shadow:9px 9px 0 #1d2b36;padding:34px 44px;text-align:center;"
    "max-width:520px;width:100%;"
    "animation:gi-pop .65s cubic-bezier(.2,1.35,.4,1) backwards}"
    ".gi-cloud{width:104px;height:auto;margin:0 auto 10px;display:block;"
    "animation:gi-in .55s .1s ease-out backwards,gi-float 3.4s .7s ease-in-out infinite}"
    ".gi-smile{stroke-dasharray:100;stroke-dashoffset:100;"
    "animation:gi-draw .75s .55s ease-out forwards}"
    ".gi-tip{opacity:0;animation:gi-fade .25s 1.2s ease-out forwards}"
    ".gi-bars{display:flex;align-items:flex-end;justify-content:center;gap:10px;"
    "height:110px;max-width:240px;margin:0 auto;border-bottom:3px solid #1d2b36}"
    ".gi-bars i{display:block;width:32px;border:3px solid #1d2b36;border-bottom:0;"
    "border-radius:8px 8px 0 0;transform-origin:bottom;"
    "animation:gi-rise .58s ease-out backwards}"
    ".gi-name{font-size:clamp(30px,5.5vw,52px);font-weight:800;letter-spacing:-.04em;"
    "margin:16px 0 8px;animation:gi-up .6s 1.35s ease-out backwards}"
    ".gi-sub{display:inline-block;background:#f1d690;border:3px solid #1d2b36;"
    "border-radius:40px;padding:4px 18px;font-weight:800;font-size:15px;"
    "animation:gi-up .6s 1.65s ease-out backwards}"
    "@keyframes gi-pop{from{opacity:0;transform:scale(.84)}}"
    "@keyframes gi-in{from{opacity:0;transform:translateY(-14px) scale(.88)}}"
    "@keyframes gi-float{0%,100%{transform:translateY(0)}50%{transform:translateY(-5px)}}"
    "@keyframes gi-draw{to{stroke-dashoffset:0}}"
    "@keyframes gi-fade{to{opacity:1}}"
    "@keyframes gi-rise{from{transform:scaleY(0)}}"
    "@keyframes gi-up{from{opacity:0;transform:translateY(20px)}}"
    "@keyframes gi-out{to{transform:translateY(-102%);visibility:hidden;pointer-events:none}}"
    "@media(prefers-reduced-motion:reduce){.gi{animation-duration:.01s;animation-delay:.8s}"
    ".gi *{animation:none!important}}"
    "</style>"
    '<div class="gi"><div class="gi-card">'
    '<svg class="gi-cloud" viewBox="0 0 120 68" fill="none" aria-hidden="true">'
    '<path d="M28 46H92C102 46 110 38.5 110 29C110 20.5 103.5 13.5 95.2 12.4'
    "C92 5 84.5 0 76 0C68 0 61 4.4 57.5 11C54.8 9.2 51.6 8.2 48 8.2"
    'C38.6 8.2 31 15.2 30 24.3C22.2 25.4 16 31.4 16 38.6C16 42.7 21.4 46 28 46Z"'
    ' fill="#e6eef4" stroke="#1d2b36" stroke-width="3" stroke-linejoin="round"/>'
    '<path class="gi-smile" d="M26 53C46 66 76 66 96 52" stroke="#df6c4f"'
    ' stroke-width="4.2" stroke-linecap="round" pathLength="100"/>'
    '<path class="gi-tip" d="M88 50L97 51.5L92.5 59.5" stroke="#df6c4f"'
    ' stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
    '<div class="gi-bars">'
    '<i style="height:34%;background:#b8d0be;animation-delay:.35s"></i>'
    '<i style="height:54%;background:#c1d2df;animation-delay:.5s"></i>'
    '<i style="height:44%;background:#f1d690;animation-delay:.65s"></i>'
    '<i style="height:76%;background:#eeae94;animation-delay:.8s"></i>'
    '<i style="height:100%;background:#1d2b36;animation-delay:.95s"></i>'
    "</div>"
    '<div class="gi-name">CampusPulse</div>'
    '<div class="gi-sub">AWS VIT Vellore</div>'
    "</div></div>"
)


def show_intro() -> None:
    """Display the intro curtain once per Streamlit browser session."""
    if "intro_seen" not in st.session_state:
        st.session_state.intro_seen = True
        st.markdown(INTRO_HTML, unsafe_allow_html=True)

