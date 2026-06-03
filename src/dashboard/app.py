"""RU Liquidity Sentinel — единый дашборд (LSI + сбор данных)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dashboard.collectors_page import render_collectors_page
from src.dashboard.lsi_page import render_lsi_page

st.set_page_config(
    page_title="RU Liquidity Sentinel",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    st.sidebar.title("RU Liquidity Sentinel")
    st.sidebar.caption("ПСБ · стресс ликвидности · 2026")

    section = st.sidebar.radio(
        "Раздел",
        ["📊 LSI (итог)", "💧 Сбор данных"],
        label_visibility="collapsed",
    )

    st.sidebar.divider()

    if section.startswith("📊"):
        render_lsi_page(st.sidebar)
    else:
        render_collectors_page(st.sidebar)


if __name__ == "__main__":
    main()
