"""Синтетические признаки для отладки агрегатора до готовности парсеров."""

import numpy as np
import pandas as pd

from src.features.schema import DEFAULT_FEATURES, FEATURE_COLUMNS

STRESS_EPISODES = {
    "2014-12": ("2014-12-01", "2014-12-31"),
    "2022-02": ("2022-02-01", "2022-03-15"),
    "2023-08": ("2023-08-01", "2023-08-31"),
}


def generate_synthetic_features(
    start: str = "2014-01-01",
    end: str = "2024-12-31",
    freq: str = "D",
    seed: int = 42,
) -> pd.DataFrame:
    """Генерирует дневной ряд с повышенным стрессом в исторических эпизодах."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq=freq)
    n = len(dates)

    df = pd.DataFrame({col: np.full(n, val) for col, val in DEFAULT_FEATURES.items()}, index=dates)

    # Базовый шум MAD ~ N(0, 0.5)
    mad_cols = [c for c in FEATURE_COLUMNS if "mad" in c]
    for col in mad_cols:
        df[col] = rng.normal(0, 0.5, n)

    # Сезонность: конец месяца / квартала
    df["m4_end_of_month"] = (dates.day >= 25).astype(float)
    df["m4_end_of_quarter"] = ((dates.month % 3 == 0) & (dates.day >= 25)).astype(float)

    # Налоговые недели (упрощённо: 25–28 число)
    tax_week = ((dates.day >= 24) & (dates.day <= 28)).astype(float)
    df["m4_tax_week"] = tax_week
    df.loc[tax_week > 0, "m4_seasonal_factor"] = 1.2

    # Исторические стресс-эпизоды
    for _, (ep_start, ep_end) in STRESS_EPISODES.items():
        mask = (dates >= ep_start) & (dates <= ep_end)
        df.loc[mask, "m2_mad_cover"] += rng.uniform(1.5, 3.0)
        df.loc[mask, "m2_mad_rate_spread"] += rng.uniform(1.0, 2.5)
        df.loc[mask, "m2_flag_demand"] = 1.0
        df.loc[mask, "m1_mad_spread"] += rng.uniform(1.0, 2.0)
        df.loc[mask, "m1_mad_ruonia"] += rng.uniform(0.8, 1.8)
        df.loc[mask, "m3_mad_cover"] += rng.uniform(1.2, 2.5)
        df.loc[mask, "m3_flag_nedospros"] = 1.0
        df.loc[mask, "m5_mad_cb"] += rng.uniform(1.0, 2.0)
        df.loc[mask, "m5_flag_budget_drain"] = 1.0
        df.loc[mask, "m5_bliq_stress"] = rng.uniform(55.0, 95.0, mask.sum())
        df.loc[mask, "m4_seasonal_factor"] = 1.35

    return df
