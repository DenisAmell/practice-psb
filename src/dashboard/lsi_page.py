"""Страница дашборда: итоговый LSI."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.aggregation.calibration import CALIBRATED_LSI
from src.aggregation.episodes import (
    all_episodes_pass_tz,
    bliquidity_to_stress_index,
    evaluate_episodes,
)
from src.aggregation.backtest import DEFAULT_BOOSTING_MODEL_PATH
from src.aggregation.lsi import LSIAggregator, LSIConfig
from src.aggregation.status import GREEN_MAX, YELLOW_MAX, lsi_to_status
from src.aggregation.weighted import module_subscores
from src.dashboard.data import FeaturesNotReadyError, data_source_label, load_features
from src.features.synthetic import STRESS_EPISODES

try:
    from liquidity_sentinel import service as ls_service
except ImportError:
    ls_service = None

STATUS_COLORS = {
    "green": "#2ecc71",
    "yellow": "#f1c40f",
    "red": "#e74c3c",
}

MODULE_LABELS = {
    "m1": "М1 · Резервы",
    "m2": "М2 · Репо ЦБ",
    "m3": "М3 · ОФЗ",
    "m4": "М4 · Налоговый календарь",
    "m5": "М5 · Казначейство",
}

# Вкладка «Сигналы»: что рисуем и как читать (не путать с вкладом LSI).
MODULE_SIGNAL_UI = {
    "m1": {
        "mad_cols": ["m1_mad_spread", "m1_mad_ruonia"],
        "mad_title": "MAD-score (отклонение от нормы за 3 года)",
        "mad_help": "Чем выше положительное значение, тем сильнее стресс по резервам/RUONIA. 0 и ниже — в норме или легче нормы.",
        "flag_cols": ["m1_flag_end_of_period"],
        "flag_help": "1 = конец периода усреднения обязательных резервов (конец месяца).",
    },
    "m2": {
        "mad_cols": ["m2_mad_cover", "m2_mad_rate_spread"],
        "mad_title": "MAD-score: переспрос на репо и спред ставки к ключевой",
        "mad_help": "Cover > 2 → флаг переспроса. Положительный MAD — аномально высокий спрос/ставка.",
        "flag_cols": ["m2_flag_demand"],
        "flag_help": "1 = переспрос на аукционе репо (demand/placement > 2).",
    },
    "m3": {
        "mad_cols": ["m3_mad_cover", "m3_mad_yield_spread"],
        "mad_title": "MAD-score: размещение ОФЗ",
        "mad_help": "Положительные всплески — недоспрос/напряжение на аукционах ОФЗ.",
        "flag_cols": ["m3_flag_nedospros", "m3_flag_perespros"],
        "flag_help": "1 = недоспрос ОФЗ или переспрос (избыток ликвидности, снижает стресс М3).",
    },
    "m4": {
        "mad_cols": ["m4_seasonal_factor"],
        "mad_title": "Seasonal factor (мультипликатор LSI, не субскор)",
        "mad_help": "1.0 = обычный день; 1.2–1.4 = налоговая неделя / конец квартала. Умножает итоговый LSI.",
        "flag_cols": ["m4_tax_week", "m4_end_of_month", "m4_end_of_quarter"],
        "flag_help": "Бинарные метки календаря ФНС (1 = да). Веса М1/М2/М5 в налоговую неделю снижаются отдельно.",
        "is_m4": True,
    },
    "m5": {
        "mad_cols": ["m5_mad_cb", "m5_mad_roskazna"],
        "mad_title": "MAD-score: ликвидность ЦБ и Росказна",
        "mad_help": "Рост дефицита ликвидности / оттока бюджетных средств → положительный MAD.",
        "flag_cols": ["m5_flag_budget_drain"],
        "flag_help": "1 = резкий недельный отток по данным bliquidity/корсчетам.",
    },
}


# Меняется при правках формулы — сбрасывает st.cache_data без ручного рестарта.
LSI_CACHE_VERSION = f"peak={CALIBRATED_LSI.peak_blend}|methods=formula,ml"


def _lsi_config(mode: str) -> LSIConfig:
    """formula — baseline; ml — бустинг поверх формулы (если есть модель)."""
    if mode == "formula":
        return LSIConfig(method="weighted")
    model_path = str(DEFAULT_BOOSTING_MODEL_PATH)
    if mode == "ml" and DEFAULT_BOOSTING_MODEL_PATH.exists():
        return LSIConfig(
            method="boosting",
            boosting_model_path=model_path,
            boosting_blend=0.35,
        )
    return LSIConfig(method="weighted")


LSI_METHOD_LABELS = {
    "formula": "Baseline (формула)",
    "ml": "ML",
}


@st.cache_data(show_spinner="Расчёт LSI…")
def compute_lsi(
    features: pd.DataFrame,
    mode: str,
    _cache_version: str = LSI_CACHE_VERSION,
) -> pd.DataFrame:
    del _cache_version
    return LSIAggregator(_lsi_config(mode)).aggregate(features)


def _status_emoji(status: str) -> str:
    return {"green": "🟢", "yellow": "🟡", "red": "🔴"}.get(status, "⚪")


def _lsi_cell_style(val: float) -> str:
    if pd.isna(val):
        return ""
    v = float(val)
    if v < GREEN_MAX:
        return "background-color: #d5f5e3; color: #1e4620"
    if v < YELLOW_MAX:
        return "background-color: #fcf3cf; color: #7d6608"
    return "background-color: #fadbd8; color: #78281f"


def _style_episodes_table(df: pd.DataFrame) -> "pd.io.formats.style.Styler":
    cols = [c for c in ("mean_lsi", "max_lsi", "mean_ground_truth") if c in df.columns]

    def row_style(row):
        styles = [""] * len(row)
        for i, col in enumerate(row.index):
            if col in cols:
                styles[i] = _lsi_cell_style(row[col])
        return styles

    return df.style.apply(row_style, axis=1)


STATUS_LABELS_RU = {
    "green": "зелёная",
    "yellow": "жёлтая",
    "red": "красная",
}


_ZONE_BOUNDARIES = (GREEN_MAX, YELLOW_MAX)


def _zone_for_lsi(y: float) -> str:
    return lsi_to_status(y).value


def _interp_at_lsi(
    t0: pd.Timestamp, y0: float, t1: pd.Timestamp, y1: float, y_target: float
) -> tuple[pd.Timestamp, float]:
    if y1 == y0:
        return pd.Timestamp(t0), float(y0)
    frac = (y_target - y0) / (y1 - y0)
    frac = max(0.0, min(1.0, frac))
    t_ns = int(pd.Timestamp(t0).value + frac * (pd.Timestamp(t1).value - pd.Timestamp(t0).value))
    return pd.Timestamp(t_ns), float(y_target)


def _split_day_segment(r0: pd.Series, r1: pd.Series) -> list[tuple[tuple, tuple, str]]:
    """Разбить отрезок между двумя днями в точках пересечения порогов 40 и 70."""
    t0, y0 = pd.Timestamp(r0["date"]), float(r0["lsi"])
    t1, y1 = pd.Timestamp(r1["date"]), float(r1["lsi"])

    knots: list[tuple[pd.Timestamp, float]] = [(t0, y0)]
    y_lo, y_hi = min(y0, y1), max(y0, y1)
    for boundary in _ZONE_BOUNDARIES:
        if y_lo < boundary < y_hi:
            knots.append(_interp_at_lsi(t0, y0, t1, y1, boundary))
    knots.append((t1, y1))
    knots.sort(key=lambda p: p[0].value)

    parts: list[tuple[tuple, tuple, str]] = []
    for i in range(len(knots) - 1):
        ta, ya = knots[i]
        tb, yb = knots[i + 1]
        if ta.value == tb.value:
            continue
        status = _zone_for_lsi((ya + yb) / 2)
        parts.append(((ta, ya), (tb, yb), status))
    return parts


def _status_color(title: str = "Зона", *, legend: bool = True) -> alt.Color:
    enc = alt.Color(
        "status:N",
        scale=alt.Scale(
            domain=["green", "yellow", "red"],
            range=[
                STATUS_COLORS["green"],
                STATUS_COLORS["yellow"],
                STATUS_COLORS["red"],
            ],
        ),
    )
    if legend:
        enc = enc.legend(
            title=title,
            labelExpr="{'green':'зелёная','yellow':'жёлтая','red':'красная'}[datum.label]",
        )
    else:
        enc = enc.legend(None)
    return enc


def _lsi_line_segments(plot_df: pd.DataFrame) -> pd.DataFrame:
    """Длинный формат: подотрезки с цветом по зоне LSI (пересечение 40/70)."""
    if len(plot_df) < 2:
        return pd.DataFrame(columns=["date", "lsi", "status", "segment_id"])

    rows: list[dict] = []
    seg_id = 0
    for i in range(len(plot_df) - 1):
        for (ta, ya), (tb, yb), status in _split_day_segment(
            plot_df.iloc[i], plot_df.iloc[i + 1]
        ):
            rows.append({"date": ta, "lsi": ya, "status": status, "segment_id": seg_id})
            rows.append({"date": tb, "lsi": yb, "status": status, "segment_id": seg_id})
            seg_id += 1
    return pd.DataFrame(rows)


def _lsi_zone_layer(x_min: pd.Timestamp, x_max: pd.Timestamp) -> alt.Chart:
    zones = pd.DataFrame(
        [
            {"y0": 0, "y1": GREEN_MAX, "fill": "#d5f5e3"},
            {"y0": GREEN_MAX, "y1": YELLOW_MAX, "fill": "#fcf3cf"},
            {"y0": YELLOW_MAX, "y1": 100, "fill": "#fadbd8"},
        ]
    )
    zones["x0"] = x_min
    zones["x1"] = x_max
    return alt.Chart(zones).mark_rect(opacity=0.45, tooltip=None).encode(
        x=alt.X("x0:T"),
        x2="x1:T",
        y=alt.Y("y0:Q", scale=alt.Scale(domain=[0, 100], clamp=True)),
        y2="y1:Q",
        color=alt.Color("fill:N", scale=None, legend=None),
    )


def chart_lsi_timeline(lsi_df: pd.DataFrame) -> alt.Chart:
    plot_df = lsi_df[["lsi"]].copy()
    if "status" in lsi_df.columns:
        plot_df["status"] = lsi_df["status"]
    else:
        plot_df["status"] = plot_df["lsi"].apply(lambda v: lsi_to_status(float(v)).value)
    plot_df = plot_df.reset_index()
    plot_df.columns = ["date", "lsi", "status"]
    plot_df["zone"] = plot_df["status"].map(STATUS_LABELS_RU)

    x_min, x_max = plot_df["date"].min(), plot_df["date"].max()
    zones = _lsi_zone_layer(x_min, x_max)

    thresholds = pd.DataFrame({"y": [GREEN_MAX, YELLOW_MAX], "label": ["40", "70"]})
    rules = (
        alt.Chart(thresholds)
        .mark_rule(strokeDash=[4, 4], color="#888")
        .encode(y="y:Q")
    )

    x_date = alt.X(
        "date:T",
        title="",
        axis=alt.Axis(format="%b %Y", labelAngle=-35, labelOverlap=False),
    )
    y_enc = alt.Y("lsi:Q", scale=alt.Scale(domain=[0, 100], clamp=True), title="LSI")
    tooltip = [
        alt.Tooltip("date:T", title="Дата", format="%d.%m.%Y"),
        alt.Tooltip("lsi:Q", title="LSI", format=".1f"),
        alt.Tooltip("zone:N", title="Статус"),
    ]

    # Подотрезки режутся на порогах 40/70 — цвет совпадает с фоновой зоной.
    seg_df = _lsi_line_segments(plot_df)
    line = (
        alt.Chart(seg_df)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=x_date,
            y=y_enc,
            color=_status_color(legend=False),
            detail="segment_id:N",
        )
    )
    points = (
        alt.Chart(plot_df)
        .mark_circle(size=35, opacity=0.85)
        .encode(
            x=x_date,
            y=y_enc,
            color=_status_color(),
            tooltip=tooltip,
        )
    )

    return (zones + rules + line + points).resolve_scale(y="shared").interactive()


def chart_contrib_bars(contrib: pd.Series, subscores: dict) -> alt.Chart:
    rows = []
    keys = ["m1", "m2", "m3", "m5"]
    for k in keys:
        label = MODULE_LABELS[k]
        sc = subscores.get(k, 0.0)
        rows.append(
            {
                "module": label,
                "contrib": float(contrib.get(label, 0.0)),
                "subscore": sc,
                "zone": STATUS_LABELS_RU[lsi_to_status(sc).value],
            }
        )
    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_bar(color="#4a90a4")
        .encode(
            x=alt.X("module:N", title=""),
            y=alt.Y("contrib:Q", title="Вклад в LSI (пункты)"),
            tooltip=[
                alt.Tooltip("module:N", title="Модуль"),
                alt.Tooltip("contrib:Q", title="Вклад", format=".2f"),
                alt.Tooltip("subscore:Q", title="Субскор", format=".1f"),
                alt.Tooltip("zone:N", title="Зона субскора"),
            ],
        )
        .interactive()
    )


def render_alerts(lsi_value: float, flags: list) -> None:
    status = lsi_to_status(lsi_value)
    if status.value == "red":
        st.error(f"**Алерт:** LSI = {lsi_value:.1f} — КРАСНАЯ зона (≥ {YELLOW_MAX:.0f})")
    elif status.value == "yellow":
        st.warning(f"**Внимание:** LSI = {lsi_value:.1f} — ЖЁЛТАЯ зона ({GREEN_MAX:.0f}–{YELLOW_MAX:.0f})")
    else:
        st.success(f"LSI = {lsi_value:.1f} — зелёная зона (< {GREEN_MAX:.0f})")

    if flags:
        st.markdown("**Активные флаги:** " + " · ".join(f"`{f}`" for f in flags))


def page_overview(
    features: pd.DataFrame,
    lsi_df: pd.DataFrame,
    selected: pd.Timestamp,
    lsi_mode: str = "formula",
) -> None:
    row = lsi_df.loc[selected]
    agg = LSIAggregator(_lsi_config(lsi_mode))
    expl = agg.explain_latest(features.loc[:selected])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("LSI", f"{row['lsi']:.1f}", help="Liquidity Stress Index, 0–100")
    c2.metric("Статус", f"{_status_emoji(row['status'])} {row['status_label']}")
    c3.metric("Seasonal factor (М4)", f"{row['seasonal_factor']:.2f}")
    c4.metric("Дата", selected.strftime("%d.%m.%Y"))

    render_alerts(float(row["lsi"]), expl["active_flags"])

    st.subheader("Динамика LSI")
    window = lsi_df.loc[:selected].tail(365 * 2)
    st.altair_chart(chart_lsi_timeline(window), use_container_width=True)
    w0, w1 = window.index.min(), window.index.max()
    years = sorted(window.index.year.unique())
    st.caption(
        f"2 года до выбранной даты · {w0:%d.%m.%Y} — {w1:%d.%m.%Y} ({len(window)} дн.) · "
        f"{', '.join(str(y) for y in years)}"
    )

    st.subheader("Вклад модулей")
    contrib = pd.Series(
        {
            MODULE_LABELS["m1"]: row["contrib_m1"],
            MODULE_LABELS["m2"]: row["contrib_m2"],
            MODULE_LABELS["m3"]: row["contrib_m3"],
            MODULE_LABELS["m5"]: row["contrib_m5"],
        }
    )
    st.altair_chart(
        chart_contrib_bars(contrib, module_subscores(features.loc[selected], date=selected)),
        use_container_width=True,
    )
    st.caption("Вклад модулей в LSI, пункты.")

    with st.expander("Детали расчёта"):
        expl_full = dict(expl)
        expl_full["subscores"] = module_subscores(features.loc[selected], date=selected)
        st.json(expl_full)


def page_modules(features: pd.DataFrame) -> None:
    st.subheader("Сигналы модулей")
    with st.expander("Как читать графики", expanded=False):
        st.markdown(
            "**MAD** — отклонение от медианы за 3 года; в LSI идут только положительные значения.\n\n"
            "**Флаги** — события 0/1 (репо, ОФЗ, налоговая неделя).\n\n"
            "**М4** умножает LSI (`seasonal_factor`), в сумму субскоров не входит."
        )

    window = features.tail(365 * 2)
    tab_labels = [MODULE_LABELS[k] for k in ("m1", "m2", "m3", "m4", "m5")]
    tabs = st.tabs(tab_labels)

    for tab, mod_key in zip(tabs, ("m1", "m2", "m3", "m4", "m5")):
        spec = MODULE_SIGNAL_UI[mod_key]
        with tab:
            st.caption(spec["mad_title"])
            st.caption(spec["mad_help"])
            st.line_chart(window[spec["mad_cols"]])

            if spec.get("flag_cols"):
                st.caption("Флаги (0/1)" if not spec.get("is_m4") else "Метки календаря (0/1)")
                st.caption(spec["flag_help"])
                st.line_chart(window[spec["flag_cols"]])


def _load_ground_truth(lsi_index: pd.DatetimeIndex, lsi_series: pd.Series) -> tuple:
    """(ground_truth series, is_real_bliquidity)."""
    if ls_service is not None:
        bliq = ls_service.load_processed("cbr_bliquidity")
        gt = bliquidity_to_stress_index(bliq, lsi_index)
        if gt is not None and gt.notna().sum() > 30:
            return gt.rename("ground_truth"), True
    return (lsi_series * 0.9 + 5).rename("ground_truth"), False


def page_episodes(lsi_df: pd.DataFrame) -> None:
    st.subheader("Стресс-эпизоды (backtest)")
    st.caption(
        "Референсные окна: 2014-12, 2022-02…03-15, 2023-08. "
        "Сравнение с прокси bliquidity ЦБ."
    )

    ground_truth, gt_real = _load_ground_truth(lsi_df.index, lsi_df["lsi"])
    if not gt_real:
        st.warning("Нет cbr_bliquidity — ground truth недоступен.")

    episodes = evaluate_episodes(lsi_df["lsi"], ground_truth, STRESS_EPISODES)
    if all_episodes_pass_tz(episodes):
        st.success("Все референсные эпизоды проходят пороги.")
    else:
        failed = episodes.loc[~episodes["tz_ok"], ["episode", "tz_note"]]
        st.error(
            "Не прошли: "
            + "; ".join(f"{r.episode} ({r.tz_note})" for _, r in failed.iterrows())
        )
    show = episodes.rename(
        columns={"tz_ok": "критерий OK", "tz_note": "примечание"},
        errors="ignore",
    )
    st.dataframe(_style_episodes_table(show), use_container_width=True, hide_index=True)

    st.markdown(
        f"**Пороги:** 🟢 LSI &lt; {GREEN_MAX:.0f} · "
        f"🟡 {GREEN_MAX:.0f}–{YELLOW_MAX:.0f} · 🔴 ≥ {YELLOW_MAX:.0f}"
    )

    for _, ep in episodes.iterrows():
        mask = (lsi_df.index >= ep["start"]) & (lsi_df.index <= ep["end"])
        part = lsi_df.loc[mask, ["lsi", "status"]].copy()
        if part.empty:
            continue
        ok = ep.get("tz_ok", True)
        ok_tag = "OK" if ok else ep.get("tz_note", "")
        st.caption(
            f"**{ep['episode']}** ({ep['start']} — {ep['end']}) · "
            f"max {ep['max_lsi']} · {ep['verdict']} · {ok_tag}"
        )
        st.altair_chart(chart_lsi_timeline(part), use_container_width=True)


def page_analyst_placeholder() -> None:
    st.subheader("Аналитик (LLM)")
    st.caption("Заглушка под LLM-аналитика.")


def render_lsi_page(sidebar) -> None:
    """LSI-раздел; sidebar — контекстный менеджер st.sidebar."""
    with sidebar:
        st.subheader("LSI")

        if st.button("🔄 Пересобрать признаки", use_container_width=True):
            try:
                from src.pipeline.build_features import save_features

                save_features()
                st.cache_data.clear()
                st.success("Признаки обновлены")
            except Exception as exc:
                st.error(str(exc))

        lsi_mode = st.radio(
            "Метод LSI",
            options=["formula", "ml"],
            format_func=lambda m: LSI_METHOD_LABELS[m],
            index=0,
            key="lsi_method",
        )
        if lsi_mode == "ml" and not DEFAULT_BOOSTING_MODEL_PATH.exists():
            st.warning("Нет модели — считаем baseline (формула).")
            lsi_mode = "formula"

        try:
            features = load_features()
        except FeaturesNotReadyError as exc:
            st.error(str(exc))
            st.stop()

        lsi_df = compute_lsi(features, lsi_mode)
        st.caption(f"{data_source_label(features)} · {LSI_METHOD_LABELS[lsi_mode]}")

        min_d, max_d = features.index.min(), features.index.max()
        selected = st.date_input(
            "Дата",
            value=max_d.date(),
            min_value=min_d.date(),
            max_value=max_d.date(),
            key="lsi_date",
        )
        selected_ts = pd.Timestamp(selected)
        if selected_ts not in lsi_df.index:
            pos = lsi_df.index.get_indexer([selected_ts], method="nearest")[0]
            selected_ts = lsi_df.index[pos]

        st.divider()
        st.markdown("**Пороги**")
        st.markdown(f"🟢 0 – {GREEN_MAX:.0f}")
        st.markdown(f"🟡 {GREEN_MAX:.0f} – {YELLOW_MAX:.0f}")
        st.markdown(f"🔴 {YELLOW_MAX:.0f} – 100")

    st.title("Liquidity Stress Index")
    st.caption("Индекс стресса ликвидности, 0–100")

    tab_overview, tab_modules, tab_episodes, tab_analyst = st.tabs(
        ["Обзор", "Сигналы", "Стресс-эпизоды", "Аналитик"]
    )
    with tab_overview:
        page_overview(features, lsi_df, selected_ts, lsi_mode)
    with tab_modules:
        page_modules(features)
    with tab_episodes:
        page_episodes(lsi_df)
    with tab_analyst:
        page_analyst_placeholder()
