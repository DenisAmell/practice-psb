"""Загрузка CSV из data/processed (слой коллекторов)."""

from __future__ import annotations

from typing import Optional

import pandas as pd

from liquidity_sentinel import service


def load_collector(key: str) -> Optional[pd.DataFrame]:
    df = service.load_processed(key)
    if df is None or df.empty:
        return None
    return df


def daily_index_from(
    *frames: Optional[pd.DataFrame],
    date_cols: tuple = ("date", "avg_period", "auction_date", "payment_date"),
) -> pd.DatetimeIndex:
    """Общий дневной индекс по min/max дат во всех фреймах."""
    mins, maxs = [], []
    for df in frames:
        if df is None or df.empty:
            continue
        for col in date_cols:
            if col in df.columns:
                s = pd.to_datetime(df[col], errors="coerce").dropna()
                if not s.empty:
                    mins.append(s.min())
                    maxs.append(s.max())
    if not mins:
        return pd.date_range("2014-01-01", pd.Timestamp.today(), freq="D")
    start = min(mins).normalize()
    end = max(maxs).normalize()
    return pd.date_range(start, end, freq="D")


def events_to_daily(
    df: pd.DataFrame,
    date_col: str,
    value_cols: list,
    daily_index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """События (аукционы, периоды) → дневной ряд с forward-fill."""
    if df is None or df.empty:
        return pd.DataFrame(index=daily_index, columns=value_cols)

    part = df.copy()
    part[date_col] = pd.to_datetime(part[date_col], errors="coerce")
    part = part.dropna(subset=[date_col]).set_index(date_col).sort_index()
    part = part[value_cols].apply(pd.to_numeric, errors="coerce")
    part = part[~part.index.duplicated(keep="last")]
    daily = part.reindex(daily_index).ffill()
    return daily
