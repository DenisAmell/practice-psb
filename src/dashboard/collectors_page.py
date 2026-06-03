"""Страница дашборда: сбор и просмотр сырых данных (этап 1)."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

from liquidity_sentinel import config, service
from liquidity_sentinel.collectors import ALL_COLLECTORS

try:
    from streamlit_autorefresh import st_autorefresh
except ImportError:
    st_autorefresh = None

KEY_LABELS = {c.key: f"[{c.module}] {c.title}" for c in ALL_COLLECTORS}


@st.cache_data(show_spinner=False)
def collect_online(keys: tuple, date_from: dt.date, date_to: dt.date, bust: int):
    collectors = [service.BY_KEY[k] for k in keys]
    results = service.run_collectors(collectors, date_from, date_to)
    service.write_manifest(results, date_from, date_to)
    return [r.to_dict() for r in results]


def latest(df, value_col: str, date_col: str = "date"):
    if df is None or df.empty or value_col not in df.columns:
        return None, None
    s = df.dropna(subset=[value_col]).sort_values(date_col if date_col in df.columns else df.columns[0])
    if s.empty:
        return None, None
    row = s.iloc[-1]
    d = row[date_col] if date_col in df.columns else None
    return row[value_col], (d.date() if hasattr(d, "date") else d)


def render_collectors_page(sidebar) -> None:
    with sidebar:
        st.subheader("Сбор данных")
        mode = st.radio(
            "Режим",
            ["🟢 Онлайн", "💾 Офлайн"],
            help="Онлайн — из источников. Офлайн — CSV из data/processed/",
            key="col_mode",
        )
        online = mode.startswith("🟢")

        selected = st.multiselect(
            "Источники",
            options=list(KEY_LABELS),
            default=list(KEY_LABELS),
            format_func=lambda k: KEY_LABELS[k],
            key="col_sources",
        )
        if not selected:
            selected = list(KEY_LABELS)

        col_a, col_b = st.columns(2)
        default_from = dt.date.today() - dt.timedelta(days=365) if online else config.DEFAULT_FROM
        date_from = col_a.date_input("С", value=default_from, key="col_from")
        date_to = col_b.date_input("По", value=dt.date.today(), key="col_to")

        st.session_state.setdefault("bust", 0)

        if online:
            auto = st.checkbox("Авто-обновление", value=False, key="col_auto")
            interval = st.slider("Интервал, сек", 30, 600, 120, step=30, disabled=not auto, key="col_interval")
            if st.button("🔄 Обновить", use_container_width=True, key="col_refresh"):
                st.session_state.bust += 1
                st.cache_data.clear()
            if auto and st_autorefresh is not None:
                tick = st_autorefresh(interval=interval * 1000, key="col_autorefresh")
                st.session_state.bust = tick
            elif auto:
                st.warning("Установите: pip install streamlit-autorefresh")
        else:
            st.info("Чтение из `data/processed/`. Сбор: CLI или онлайн-режим.")

    if online:
        with st.spinner("Сбор данных из источников…"):
            results = collect_online(tuple(selected), date_from, date_to, st.session_state.bust)
        manifest = service.load_manifest()
    else:
        manifest = service.load_manifest()
        results = manifest["results"] if manifest else []

    data = {k: service.load_processed(k) for k in KEY_LABELS}

    st.title("Мониторинг сбора данных")
    st.caption("Этап 1 · проверка коллекторов и сырых индикаторов")

    run_at = manifest.get("run_at") if manifest else None
    c1, c2, c3 = st.columns([2, 1, 1])
    c1.markdown(f"**Режим:** {'🟢 Онлайн' if online else '💾 Офлайн'}")
    c2.metric("Последний сбор", run_at.replace("T", " ") if run_at else "—")
    ok_n = sum(1 for r in results if r.get("status") == "ok")
    c3.metric("Источников OK", f"{ok_n}/{len(results)}" if results else "—")

    kr, _ = latest(data["cbr_keyrate"], "key_rate_pct")
    ru, _ = latest(data["cbr_ruonia"], "ruonia_pct")
    lq, _ = latest(data["cbr_bliquidity"], "liq_deficit_surplus")
    rgbi = data["moex_rgbi"]
    rgbi_y = None
    if rgbi is not None and not rgbi.empty and "yield_pct" in rgbi.columns:
        sub = rgbi[rgbi.get("index") == "RGBI"] if "index" in rgbi.columns else rgbi
        rgbi_y, _ = latest(sub, "yield_pct")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Ключевая ставка, %", f"{kr:.2f}" if kr is not None else "—")
    m2.metric("RUONIA, %", f"{ru:.2f}" if ru is not None else "—")
    m3.metric("Дефицит(+)/профицит(−), млрд ₽", f"{lq:,.0f}".replace(",", " ") if lq is not None else "—")
    m4.metric("RGBI, %", f"{rgbi_y:.2f}" if rgbi_y is not None else "—")

    st.divider()

    tab_status, t1, t2, t3, t5 = st.tabs(
        ["📋 Статус", "M1", "M2", "M3", "M5"]
    )

    with tab_status:
        if results:
            df_st = pd.DataFrame(results)[["key", "module", "title", "status", "rows", "error"]]
            df_st.columns = ["ключ", "модуль", "источник", "статус", "строк", "ошибка"]
            st.dataframe(df_st, use_container_width=True, hide_index=True)
        else:
            st.info("Нет данных. Онлайн → «Обновить» или `python -m liquidity_sentinel.cli`.")

    with t1:
        res = data["cbr_reserves"]
        if res is not None and not res.empty:
            st.line_chart(res.set_index("avg_period")[["averaging_spread_bln"]])
        ruo = data["cbr_ruonia"]
        if ruo is not None and not ruo.empty:
            st.dataframe(ruo, use_container_width=True, hide_index=True)

    with t2:
        kr_df = data["cbr_keyrate"]
        if kr_df is not None and not kr_df.empty:
            st.line_chart(kr_df.set_index("date")[["key_rate_pct"]])
        repo = data["cbr_repo"]
        if repo is not None and not repo.empty and "weighted_rate_pct" in repo.columns:
            seven = repo[repo.get("term_days") == 7] if "term_days" in repo.columns else repo
            if not seven.empty:
                st.line_chart(seven.set_index("date")[["weighted_rate_pct"]])

    with t3:
        ofz = data["minfin_ofz"]
        if ofz is not None and not ofz.empty and "cover_ratio" in ofz.columns:
            st.bar_chart(ofz.set_index("auction_date")[["cover_ratio"]])
        rg = data["moex_rgbi"]
        if rg is not None and not rg.empty and "yield_pct" in rg.columns:
            piv = rg.pivot_table(index="date", columns="index", values="yield_pct")
            st.line_chart(piv)

    with t5:
        bl = data["cbr_bliquidity"]
        if bl is not None and not bl.empty:
            st.line_chart(bl.set_index("date")[["liq_deficit_surplus"]])
        rk = data["roskazna_eks"]
        if rk is not None and not rk.empty:
            st.dataframe(rk.head(20), use_container_width=True, hide_index=True)

    st.divider()
    st.caption("После сбора данных: в разделе LSI → «Пересобрать признаки»")
    st.caption("Источники: ЦБ · Минфин · Росказна · Мосбиржа")
