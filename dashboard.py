"""RU Liquidity Sentinel — дашборд сбора данных.

Два режима с переключателем в боковой панели:
  🟢 Онлайн  — данные тянутся из источников вживую (с авто-обновлением);
  💾 Офлайн  — отображаются ранее собранные CSV из data/processed.

Запуск:
    streamlit run dashboard.py
"""
from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

from liquidity_sentinel import config, service
from liquidity_sentinel.collectors import ALL_COLLECTORS

# Авто-обновление (необязательная зависимость; деградируем мягко).
try:
    from streamlit_autorefresh import st_autorefresh
except Exception:  # noqa: BLE001
    st_autorefresh = None

st.set_page_config(page_title="RU Liquidity Sentinel", page_icon="💧", layout="wide")

KEY_LABELS = {c.key: f"[{c.module}] {c.title}" for c in ALL_COLLECTORS}


# ---------------------------------------------------------------------------
# Сбор данных в онлайне (кэшируется; bust — счётчик ручного/авто обновления)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def collect_online(keys: tuple[str, ...], date_from: dt.date, date_to: dt.date, bust: int):
    collectors = [service.BY_KEY[k] for k in keys]
    results = service.run_collectors(collectors, date_from, date_to)
    service.write_manifest(results, date_from, date_to)
    return [r.to_dict() for r in results]


def latest(df: pd.DataFrame | None, value_col: str, date_col: str = "date"):
    """Последнее непустое значение метрики (значение, дата)."""
    if df is None or df.empty or value_col not in df.columns:
        return None, None
    s = df.dropna(subset=[value_col]).sort_values(date_col if date_col in df.columns else df.columns[0])
    if s.empty:
        return None, None
    row = s.iloc[-1]
    d = row[date_col] if date_col in df.columns else None
    return row[value_col], (d.date() if hasattr(d, "date") else d)


# ---------------------------------------------------------------------------
# Боковая панель — режим и параметры
# ---------------------------------------------------------------------------
st.sidebar.title("💧 Liquidity Sentinel")
st.sidebar.caption("Сбор данных денежного рынка РФ")

mode = st.sidebar.radio(
    "Режим работы",
    ["🟢 Онлайн (live)", "💾 Офлайн (сохранённые)"],
    help="Онлайн — тянуть из источников вживую. Офлайн — показать ранее собранные данные.",
)
online = mode.startswith("🟢")

st.sidebar.divider()
selected = st.sidebar.multiselect(
    "Источники",
    options=list(KEY_LABELS),
    default=list(KEY_LABELS),
    format_func=lambda k: KEY_LABELS[k],
)
if not selected:
    selected = list(KEY_LABELS)

col_a, col_b = st.sidebar.columns(2)
default_from = dt.date.today() - dt.timedelta(days=365) if online else config.DEFAULT_FROM
date_from = col_a.date_input("С даты", value=default_from, format="YYYY-MM-DD")
date_to = col_b.date_input("По дату", value=dt.date.today(), format="YYYY-MM-DD")

st.session_state.setdefault("bust", 0)

if online:
    st.sidebar.divider()
    auto = st.sidebar.checkbox("Авто-обновление", value=False)
    interval = st.sidebar.slider("Интервал, сек", 30, 600, 120, step=30, disabled=not auto)
    if st.sidebar.button("🔄 Обновить сейчас", use_container_width=True):
        st.session_state.bust += 1
        st.cache_data.clear()
    if auto:
        if st_autorefresh is not None:
            tick = st_autorefresh(interval=interval * 1000, key="auto")
            st.session_state.bust = tick
        else:
            st.sidebar.warning("Для авто-обновления установите streamlit-autorefresh")
    st.sidebar.caption("Онлайн-режим тянет данные при каждом обновлении. "
                       "Большой период замедляет сбор.")
else:
    st.sidebar.divider()
    st.sidebar.info("Данные читаются из `data/processed/`. "
                    "Чтобы пополнить — запустите сбор в онлайне или CLI.")


# ---------------------------------------------------------------------------
# Получение результатов + данных
# ---------------------------------------------------------------------------
if online:
    with st.spinner("Сбор данных из источников…"):
        results = collect_online(tuple(selected), date_from, date_to, st.session_state.bust)
    manifest = service.load_manifest()
else:
    manifest = service.load_manifest()
    results = manifest["results"] if manifest else []

data = {k: service.load_processed(k) for k in KEY_LABELS}


# ---------------------------------------------------------------------------
# Шапка и статус
# ---------------------------------------------------------------------------
st.title("RU Liquidity Sentinel — мониторинг денежного рынка")

run_at = manifest.get("run_at") if manifest else None
c1, c2, c3 = st.columns([2, 1, 1])
c1.markdown(f"**Режим:** {'🟢 Онлайн (live)' if online else '💾 Офлайн (сохранённые данные)'}")
c2.metric("Последний сбор", run_at.replace("T", " ") if run_at else "—")
ok_n = sum(1 for r in results if r.get("status") == "ok")
c3.metric("Источников OK", f"{ok_n}/{len(results)}" if results else "—")

# Ключевые индикаторы рынка.
kr, kr_d = latest(data["cbr_keyrate"], "key_rate_pct")
ru, ru_d = latest(data["cbr_ruonia"], "ruonia_pct")
lq, lq_d = latest(data["cbr_bliquidity"], "liq_deficit_surplus")
rgbi = data["moex_rgbi"]
rgbi_y = None
if rgbi is not None and not rgbi.empty and "yield_pct" in rgbi.columns:
    sub = rgbi[rgbi.get("index") == "RGBI"] if "index" in rgbi.columns else rgbi
    rgbi_y, _ = latest(sub, "yield_pct")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Ключевая ставка, %", f"{kr:.2f}" if kr is not None else "—")
m2.metric("RUONIA, %", f"{ru:.2f}" if ru is not None else "—")
m3.metric("Дефицит(+)/профицит(−), млрд ₽", f"{lq:,.0f}".replace(",", " ") if lq is not None else "—")
m4.metric("Доходность ОФЗ RGBI, %", f"{rgbi_y:.2f}" if rgbi_y is not None else "—")

st.divider()


# ---------------------------------------------------------------------------
# Вкладки по модулям
# ---------------------------------------------------------------------------
tab_status, t1, t2, t3, t5 = st.tabs(
    ["📋 Статус", "M1 · Резервы/RUONIA", "M2 · Репо/Ставка", "M3 · ОФЗ/Мосбиржа", "M5 · Казначейство"]
)

with tab_status:
    st.subheader("Статус коллекторов")
    if results:
        df_st = pd.DataFrame(results)[["key", "module", "title", "status", "rows", "error"]]
        df_st.columns = ["ключ", "модуль", "источник", "статус", "строк", "ошибка"]
        st.dataframe(df_st, use_container_width=True, hide_index=True)
    else:
        st.info("Данных ещё нет. Переключитесь в онлайн и нажмите «Обновить сейчас» "
                "или запустите `python -m liquidity_sentinel.cli`.")

with t1:
    st.subheader("M1 · Усреднение обязательных резервов")
    res = data["cbr_reserves"]
    if res is not None and not res.empty:
        st.caption("Спред усреднения = фактические остатки − обязательные резервы (млрд ₽)")
        st.line_chart(res.set_index("avg_period")[["averaging_spread_bln"]])
        st.line_chart(res.set_index("avg_period")[["actual_balances_bln", "required_avg_bln"]])
    else:
        st.info("Нет данных по резервам.")
    st.markdown("**RUONIA (снапшот ЦБ)**")
    ruo = data["cbr_ruonia"]
    if ruo is not None and not ruo.empty:
        st.dataframe(ruo, use_container_width=True, hide_index=True)
    else:
        st.info("Нет данных RUONIA.")

with t2:
    st.subheader("M2 · Аукционы репо ЦБ и ключевая ставка")
    kr_df = data["cbr_keyrate"]
    if kr_df is not None and not kr_df.empty:
        st.caption("Ключевая ставка, % годовых")
        st.line_chart(kr_df.set_index("date")[["key_rate_pct"]])
    repo = data["cbr_repo"]
    if repo is not None and not repo.empty and "weighted_rate_pct" in repo.columns:
        seven = repo[repo.get("term_days") == 7] if "term_days" in repo.columns else repo
        st.caption("Средневзвешенная ставка репо (7-дн), % годовых")
        if not seven.empty:
            st.line_chart(seven.set_index("date")[["weighted_rate_pct"]])
        st.caption("Объём размещения на аукционах репо, млн ₽")
        st.bar_chart(repo.set_index("date")[["placement_mln"]])
    else:
        st.info("Нет данных по репо.")

with t3:
    st.subheader("M3 · Размещение ОФЗ (Минфин) и индексы Мосбиржи")
    ofz = data["minfin_ofz"]
    if ofz is not None and not ofz.empty:
        if "cover_ratio" in ofz.columns:
            st.caption("Cover ratio аукционов ОФЗ (спрос / предложение)")
            st.bar_chart(ofz.set_index("auction_date")[["cover_ratio"]])
        if "cutoff_yield_pct" in ofz.columns:
            st.caption("Доходность по цене отсечения, % годовых")
            st.line_chart(ofz.set_index("auction_date")[["cutoff_yield_pct"]])
        st.dataframe(ofz.tail(15), use_container_width=True, hide_index=True)
    else:
        st.info("Нет данных по аукционам ОФЗ.")
    rg = data["moex_rgbi"]
    if rg is not None and not rg.empty and "yield_pct" in rg.columns:
        st.caption("Доходность индексов гособлигаций Мосбиржи, %")
        piv = rg.pivot_table(index="date", columns="index", values="yield_pct")
        st.line_chart(piv)

with t5:
    st.subheader("M5 · Средства федерального казначейства / ликвидность")
    bl = data["cbr_bliquidity"]
    if bl is not None and not bl.empty:
        st.caption("Дефицит(+)/профицит(−) ликвидности банковского сектора, млрд ₽ — ground truth")
        st.line_chart(bl.set_index("date")[["liq_deficit_surplus"]])
        if "corr_accounts_bln" in bl.columns:
            st.caption("Средства банков на корсчетах в ЦБ, млрд ₽")
            st.line_chart(bl.set_index("date")[["corr_accounts_bln"]])
    else:
        st.info("Нет данных по ликвидности.")
    st.markdown("**Росказна — размещение ЕКС на депозитах**")
    rk = data["roskazna_eks"]
    if rk is not None and not rk.empty:
        st.dataframe(rk.head(20), use_container_width=True, hide_index=True)
    else:
        st.info("Табличные данные Росказны не распознаны (см. сырой HTML в data/raw).")
    sors = data["cbr_sors"]
    if sors is not None and not sors.empty:
        st.caption(f"СОРС ЦБ: обнаружено Excel-файлов — {len(sors)}")

st.divider()
st.caption("Источники: ЦБ РФ · Минфин · Росказна · Мосбиржа (ISS). "
           "Этап 1 ТЗ: автоматический сбор данных.")
