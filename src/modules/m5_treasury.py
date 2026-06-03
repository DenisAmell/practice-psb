"""M5 — средства федерального казначейства / ликвидность ЦБ."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.aggregation.episodes import bliquidity_to_lsi_stress_index
from src.modules.io_loaders import load_collector
from src.utils.mad import mad_score_series

DRAIN_WEEKLY_BLN = 300.0


def compute_m5(daily_index: pd.DatetimeIndex) -> pd.DataFrame:
    bliq = load_collector("cbr_bliquidity")
    roskazna = load_collector("roskazna_eks")

    out = pd.DataFrame(index=daily_index)
    out["m5_mad_cb"] = 0.0
    out["m5_mad_roskazna"] = 0.0
    out["m5_flag_budget_drain"] = 0.0
    out["m5_bliq_stress"] = 0.0

    if bliq is not None and not bliq.empty:
        b = bliq.copy()
        b["date"] = pd.to_datetime(b["date"], errors="coerce")
        b = b.dropna(subset=["date"]).set_index("date").sort_index()

        if "liq_deficit_surplus" in b.columns:
            deficit = pd.to_numeric(b["liq_deficit_surplus"], errors="coerce")
            deficit_daily = deficit.reindex(daily_index).ffill()
            delta_daily = deficit.diff(5).reindex(daily_index).ffill()
            # Уровень дефицита (+) и недельная дельта — слабый diff не должен гасить эпизод 2023-08.
            level_stress = deficit_daily.clip(lower=0)
            mad_delta = mad_score_series(delta_daily)
            mad_level = mad_score_series(level_stress)
            combined = pd.concat([mad_delta, mad_level], axis=1).max(axis=1).fillna(0.0)
            # Между недельными публикациями ЦБ не обнуляем сигнал (до 10 дней).
            out["m5_mad_cb"] = combined.replace(0.0, np.nan).ffill(limit=10).fillna(0.0)
            out["m5_flag_budget_drain"] = (delta_daily > DRAIN_WEEKLY_BLN).astype(float).fillna(0.0)

            stress = bliquidity_to_lsi_stress_index(b.reset_index(), daily_index)
            if stress is not None:
                out["m5_bliq_stress"] = stress.fillna(0.0)

        elif "corr_accounts_bln" in b.columns:
            delta = b["corr_accounts_bln"].diff(5) * -1  # отток с корсчетов
            delta_daily = delta.reindex(daily_index).ffill()
            out["m5_mad_cb"] = mad_score_series(delta_daily)
            out["m5_flag_budget_drain"] = (delta_daily > DRAIN_WEEKLY_BLN).astype(float).fillna(0.0)

    if roskazna is not None and not roskazna.empty:
        rk = roskazna.copy()
        date_col = next((c for c in rk.columns if "date" in c.lower()), None)
        val_col = next(
            (c for c in rk.columns if any(x in c.lower() for x in ("amount", "sum", "volume", "mln", "млн"))),
            None,
        )
        if date_col and val_col:
            rk[date_col] = pd.to_datetime(rk[date_col], errors="coerce")
            rk = rk.dropna(subset=[date_col]).set_index(date_col).sort_index()
            rk[val_col] = pd.to_numeric(rk[val_col], errors="coerce")
            delta = rk[val_col].diff(5)
            delta_daily = delta.reindex(daily_index).ffill()
            out["m5_mad_roskazna"] = mad_score_series(delta_daily)

    return out
