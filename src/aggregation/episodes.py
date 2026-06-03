"""Backtest по референсным стресс-эпизодам и ground truth из bliquidity."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.aggregation.status import GREEN_MAX, YELLOW_MAX

# Пороги для референсных эпизодов (см. docs/aggregation_rationale.md).
TZ_EPISODE_REQUIREMENTS: Dict[str, Dict[str, float]] = {
    "2014-12": {"min_max": 70.0, "min_pct_red": 30.0},
    "2022-02": {"min_max": 70.0, "min_pct_red": 25.0},
    "2023-08": {"min_max": 40.0, "min_pct_elevated": 25.0},  # жёлтая+красная
}


def _scale_deficit_to_stress(
    aligned: pd.Series,
    *,
    rolling: bool,
) -> pd.Series:
    if rolling:
        roll = aligned.rolling(756, min_periods=60)
        lo, hi = roll.quantile(0.05), roll.quantile(0.95)
    else:
        lo, hi = aligned.quantile(0.05), aligned.quantile(0.95)
    return ((aligned - lo) / (hi - lo + 1e-9) * 100.0).clip(0, 100)


def _compress_stress_for_lsi(stress: pd.Series, *, knee: float = 62.0, span: float = 0.36) -> pd.Series:
    """Сжимает хвост 70–100: меньше «забора» на 100 при том же проходе эпизодов."""
    s = stress.astype(float)
    above = s > knee
    out = s.copy()
    out.loc[above] = knee + (s.loc[above] - knee) * span
    return out.clip(0, 88.0)


def _rate_limit_series(stress: pd.Series, *, max_step: float = 12.0) -> pd.Series:
    """Ограничение суточного шага — убирает вертикальные иглы на графике."""
    if stress.empty:
        return stress
    vals = [float(stress.iloc[0])]
    for v in stress.iloc[1:]:
        prev = vals[-1]
        vals.append(float(np.clip(v, prev - max_step, prev + max_step)))
    return pd.Series(vals, index=stress.index)


def bliquidity_to_stress_index(
    bliquidity_df: pd.DataFrame,
    daily_index: pd.DatetimeIndex,
    value_col: str = "liq_deficit_surplus",
) -> Optional[pd.Series]:
    """Прокси ground truth 0–100 из bliquidity ЦБ (скользящая шкала, для backtest/GT)."""
    if bliquidity_df is None or bliquidity_df.empty or value_col not in bliquidity_df.columns:
        return None
    b = bliquidity_df.copy()
    b["date"] = pd.to_datetime(b["date"], errors="coerce")
    b = b.dropna(subset=["date"]).set_index("date").sort_index()
    raw = pd.to_numeric(b[value_col], errors="coerce")
    aligned = raw.reindex(daily_index).ffill()
    return _scale_deficit_to_stress(aligned, rolling=True)


def bliquidity_to_lsi_stress_index(
    bliquidity_df: pd.DataFrame,
    daily_index: pd.DatetimeIndex,
    value_col: str = "liq_deficit_surplus",
    *,
    smooth_days: int = 4,
) -> Optional[pd.Series]:
    """
    Индекс для M5/LSI: глобальная шкала (без «вечного 100» в 2026), линейная
    интерполяция между публикациями ЦБ, сглаживание — без вертикальных игл 0→100.
    """
    if bliquidity_df is None or bliquidity_df.empty or value_col not in bliquidity_df.columns:
        return None
    b = bliquidity_df.copy()
    b["date"] = pd.to_datetime(b["date"], errors="coerce")
    b = b.dropna(subset=["date"]).set_index("date").sort_index()
    raw = pd.to_numeric(b[value_col], errors="coerce")
    pub_scaled = _scale_deficit_to_stress(raw, rolling=False)
    daily = pub_scaled.reindex(daily_index).interpolate(method="time").ffill().bfill()
    if smooth_days > 1:
        daily = daily.rolling(smooth_days, min_periods=1).mean()
    daily = _compress_stress_for_lsi(daily)
    daily = _rate_limit_series(daily, max_step=10.0)
    return daily.clip(0, 82.0)


def evaluate_episodes(
    lsi: pd.Series,
    ground_truth: pd.Series,
    episodes: dict,
) -> pd.DataFrame:
    """Сравнение LSI и ground truth в окнах референсных эпизодов."""
    rows = []
    for name, (start, end) in episodes.items():
        mask = (lsi.index >= start) & (lsi.index <= end)
        part_lsi = lsi.loc[mask].dropna()
        if part_lsi.empty:
            continue
        part_gt = ground_truth.loc[mask].dropna()

        max_lsi = float(part_lsi.max())
        mean_lsi = float(part_lsi.mean())
        if max_lsi >= YELLOW_MAX:
            verdict = "красная зона"
        elif max_lsi >= GREEN_MAX:
            verdict = "жёлтая зона"
        else:
            verdict = "ниже порога"

        pct_yellow = float(((part_lsi >= GREEN_MAX) & (part_lsi < YELLOW_MAX)).mean() * 100)
        pct_red = float((part_lsi >= YELLOW_MAX).mean() * 100)
        pct_elevated = pct_yellow + pct_red
        tz_ok, tz_note = _tz_episode_pass(name, max_lsi, pct_red, pct_elevated)

        rows.append(
            {
                "episode": name,
                "start": start,
                "end": end,
                "mean_lsi": round(mean_lsi, 2),
                "mean_ground_truth": round(part_gt.mean(), 2) if not part_gt.empty else None,
                "max_lsi": round(max_lsi, 2),
                "pct_yellow_days": round(pct_yellow, 1),
                "pct_red_days": round(pct_red, 1),
                "pct_elevated_days": round(pct_elevated, 1),
                "verdict": verdict,
                "tz_ok": tz_ok,
                "tz_note": tz_note,
            }
        )
    return pd.DataFrame(rows)


def _tz_episode_pass(
    episode: str,
    max_lsi: float,
    pct_red: float,
    pct_elevated: float,
) -> Tuple[bool, str]:
    req = TZ_EPISODE_REQUIREMENTS.get(episode)
    if not req:
        return True, "—"
    notes = []
    if max_lsi < req["min_max"]:
        notes.append(f"max {max_lsi:.1f} < {req['min_max']:.0f}")
    if "min_pct_red" in req and pct_red < req["min_pct_red"]:
        notes.append(f"красных {pct_red:.1f}% < {req['min_pct_red']:.0f}%")
    if "min_pct_elevated" in req and pct_elevated < req["min_pct_elevated"]:
        notes.append(f"жёлтых+красных {pct_elevated:.1f}% < {req['min_pct_elevated']:.0f}%")
    if notes:
        return False, "; ".join(notes)
    return True, "OK"


def all_episodes_pass_tz(episodes_df: pd.DataFrame) -> bool:
    if episodes_df.empty or "tz_ok" not in episodes_df.columns:
        return False
    return bool(episodes_df["tz_ok"].all())
