"""M3 — размещение ОФЗ."""

from __future__ import annotations

import pandas as pd

from src.modules.io_loaders import load_collector
from src.utils.mad import mad_score_series


def compute_m3(daily_index: pd.DatetimeIndex) -> pd.DataFrame:
    ofz = load_collector("minfin_ofz")

    out = pd.DataFrame(index=daily_index)
    out["m3_mad_cover"] = 0.0
    out["m3_mad_yield_spread"] = 0.0
    out["m3_flag_nedospros"] = 0.0
    out["m3_flag_perespros"] = 0.0

    if ofz is None or ofz.empty:
        return out

    o = ofz.copy()
    o["auction_date"] = pd.to_datetime(o["auction_date"], errors="coerce")
    o = o.dropna(subset=["auction_date"]).sort_values("auction_date")
    o["auction_date"] = o["auction_date"].dt.normalize()
    o = o.groupby("auction_date", as_index=False).last()

    if "cover_ratio" not in o.columns and {"demand_mln", "offer_mln"}.issubset(o.columns):
        o["cover_ratio"] = o["demand_mln"] / o["offer_mln"].replace(0, pd.NA)

    o = o.set_index("auction_date")

    if "cover_ratio" in o.columns:
        cover = o["cover_ratio"].reindex(daily_index).ffill()
        out["m3_mad_cover"] = mad_score_series(cover)
        out["m3_flag_nedospros"] = (cover < 1.2).astype(float).fillna(0.0)
        out["m3_flag_perespros"] = (cover > 2.0).astype(float).fillna(0.0)

    if "wavg_yield_pct" in o.columns:
        y = o["wavg_yield_pct"]
        bench = y.expanding(min_periods=3).median()
        yspread = (y - bench).reindex(daily_index).ffill()
        out["m3_mad_yield_spread"] = mad_score_series(yspread)

    return out
