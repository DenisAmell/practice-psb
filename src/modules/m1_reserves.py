"""M1 — усреднение обязательных резервов + RUONIA."""

from __future__ import annotations

import pandas as pd

from src.modules.io_loaders import load_collector
from src.utils.mad import mad_score_series


def compute_m1(daily_index: pd.DatetimeIndex) -> pd.DataFrame:
    reserves = load_collector("cbr_reserves")
    ruonia_snap = load_collector("cbr_ruonia")
    bliq = load_collector("cbr_bliquidity")

    out = pd.DataFrame(index=daily_index)
    out["m1_mad_spread"] = 0.0
    out["m1_mad_ruonia"] = 0.0
    out["m1_flag_end_of_period"] = 0.0

    if reserves is not None and not reserves.empty:
        res = reserves.copy()
        res["avg_period"] = pd.to_datetime(res["avg_period"], errors="coerce")
        res = res.dropna(subset=["avg_period"]).sort_values("avg_period")
        spread = res.set_index("avg_period")["averaging_spread_bln"]
        spread_daily = spread.reindex(daily_index).ffill()
        out["m1_mad_spread"] = mad_score_series(spread_daily)

        # Конец периода усреднения: последние 5 дней месяца периода
        period_ends = res["avg_period"] + pd.offsets.MonthEnd(0)
        for pe in period_ends:
            mask = (daily_index >= pe - pd.Timedelta(days=4)) & (daily_index <= pe)
            out.loc[mask, "m1_flag_end_of_period"] = 1.0

    # RUONIA: снапшот + накопление; дополнительно из bliquidity если появится колонка
    ruonia_series = pd.Series(index=daily_index, dtype=float)
    if ruonia_snap is not None and not ruonia_snap.empty:
        ru = ruonia_snap.copy()
        ru["date"] = pd.to_datetime(ru["date"], errors="coerce")
        ru = ru.dropna(subset=["date"]).set_index("date")["ruonia_pct"]
        ruonia_series = ru.reindex(daily_index).ffill()

    if bliq is not None and not bliq.empty and "ruonia_pct" in bliq.columns:
        b = bliq.copy()
        b["date"] = pd.to_datetime(b["date"], errors="coerce")
        b = b.dropna(subset=["date"]).set_index("date")["ruonia_pct"]
        ruonia_series = ruonia_series.combine_first(b.reindex(daily_index).ffill())

    if ruonia_series.notna().any():
        out["m1_mad_ruonia"] = mad_score_series(ruonia_series.ffill())

    return out
