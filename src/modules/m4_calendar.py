"""M4 — налоговый календарь ФНС (Open Data XML) и сезонность."""

from __future__ import annotations

import pandas as pd

from src.modules.io_loaders import load_collector

# Окно «налоговой недели»: ~7 дней до и ~3 после ключевой даты.
_TAX_WEEK_BEFORE = 7
_TAX_WEEK_AFTER = 3


def _fallback_calendar(daily_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Упрощённый календарь, если CSV коллектора ещё нет."""
    dates = daily_index
    tax_week = ((dates.day >= 24) & (dates.day <= 28)).astype(float)
    end_of_month = (dates.day >= 25).astype(float)
    end_of_quarter = ((dates.month % 3 == 0) & (dates.day >= 25)).astype(float)

    seasonal = pd.Series(1.0, index=dates)
    seasonal.loc[tax_week > 0] = 1.2
    seasonal.loc[end_of_quarter > 0] = seasonal.loc[end_of_quarter > 0].clip(lower=1.25)
    seasonal = seasonal.clip(1.0, 1.4)

    return pd.DataFrame(
        {
            "m4_tax_week": tax_week,
            "m4_end_of_month": end_of_month,
            "m4_end_of_quarter": end_of_quarter,
            "m4_seasonal_factor": seasonal,
        },
        index=dates,
    )


def _tax_week_from_calendar(cal: pd.DataFrame, daily_index: pd.DatetimeIndex) -> pd.Series:
    tax_week = pd.Series(0.0, index=daily_index)
    if cal is None or cal.empty:
        return tax_week

    pay = cal.copy()
    pay["payment_date"] = pd.to_datetime(pay["payment_date"], errors="coerce")
    pay = pay.dropna(subset=["payment_date"])
    if "is_major" in pay.columns:
        major = pay[pay["is_major"].astype(str).str.lower().isin(("true", "1", "yes"))]
        if not major.empty:
            pay = major

    for ts in pay["payment_date"].dt.normalize().unique():
        start = ts - pd.Timedelta(days=_TAX_WEEK_BEFORE)
        end = ts + pd.Timedelta(days=_TAX_WEEK_AFTER)
        mask = (daily_index >= start) & (daily_index <= end)
        tax_week.loc[mask] = 1.0

    return tax_week


def compute_m4(daily_index: pd.DatetimeIndex) -> pd.DataFrame:
    cal = load_collector("fns_calendar")
    if cal is None or cal.empty:
        return _fallback_calendar(daily_index)

    dates = daily_index
    tax_week = _tax_week_from_calendar(cal, daily_index)
    end_of_month = (dates.day >= 25).astype(float)
    end_of_quarter = ((dates.month % 3 == 0) & (dates.day >= 25)).astype(float)

    # Плотность крупных платежей в окне ±3 дня — для Seasonal_Factor (1.0–1.4).
    density = pd.Series(0, index=dates, dtype=int)
    if "is_major" in cal.columns:
        pay = cal.copy()
        pay["payment_date"] = pd.to_datetime(pay["payment_date"], errors="coerce")
        pay = pay.dropna(subset=["payment_date"])
        major = pay[pay["is_major"].astype(str).str.lower().isin(("true", "1", "yes"))]
        for ts in major["payment_date"].dt.normalize():
            w = (dates >= ts - pd.Timedelta(days=3)) & (dates <= ts + pd.Timedelta(days=3))
            density.loc[w] += 1

    seasonal = pd.Series(1.0, index=dates)
    seasonal.loc[tax_week > 0] = 1.15
    seasonal.loc[density >= 2] = seasonal.loc[density >= 2].clip(lower=1.25)
    seasonal.loc[density >= 3] = seasonal.loc[density >= 3].clip(lower=1.35)
    seasonal.loc[end_of_quarter > 0] = seasonal.loc[end_of_quarter > 0].clip(lower=1.2)
    seasonal = seasonal.clip(1.0, 1.4)

    return pd.DataFrame(
        {
            "m4_tax_week": tax_week,
            "m4_end_of_month": end_of_month,
            "m4_end_of_quarter": end_of_quarter,
            "m4_seasonal_factor": seasonal,
        },
        index=dates,
    )
