"""M2 — аукционы репо ЦБ."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.modules.io_loaders import load_collector
from src.utils.mad import mad_score_series


def compute_m2(daily_index: pd.DatetimeIndex) -> pd.DataFrame:
    repo = load_collector("cbr_repo")
    keyrate = load_collector("cbr_keyrate")

    out = pd.DataFrame(index=daily_index)
    out["m2_mad_cover"] = 0.0
    out["m2_mad_rate_spread"] = 0.0
    out["m2_flag_demand"] = 0.0

    if repo is None or repo.empty:
        return out

    r = repo.copy()
    r["date"] = pd.to_datetime(r["date"], errors="coerce")
    r = r.dropna(subset=["date"])
    if "term_days" in r.columns:
        seven = r[r["term_days"] == 7]
        if not seven.empty:
            r = seven

    r = r.sort_values("date").set_index("date")

    if "demand_mln" in r.columns and "placement_mln" in r.columns:
        cover = r["demand_mln"] / r["placement_mln"].replace(0, np.nan)
    elif "placement_mln" in r.columns:
        med = r["placement_mln"].rolling(12, min_periods=3).median()
        cover = r["placement_mln"] / med.replace(0, np.nan)
    else:
        cover = pd.Series(np.nan, index=r.index)

    cover_daily = cover.reindex(daily_index).ffill()
    out["m2_mad_cover"] = mad_score_series(cover_daily)
    out["m2_flag_demand"] = (cover_daily > 2.0).astype(float).fillna(0.0)

    if "weighted_rate_pct" in r.columns and keyrate is not None and not keyrate.empty:
        kr = keyrate.copy()
        kr["date"] = pd.to_datetime(kr["date"], errors="coerce")
        kr = kr.dropna(subset=["date"]).set_index("date")["key_rate_pct"]
        spread_events = r["weighted_rate_pct"] - kr.reindex(r.index).ffill()
        spread_daily = spread_events.reindex(daily_index).ffill()
        out["m2_mad_rate_spread"] = mad_score_series(spread_daily)

    return out
