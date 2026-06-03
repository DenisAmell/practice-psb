"""MAD-нормализация (скользящее окно 3 года)."""

import numpy as np
import pandas as pd

MAD_WINDOW_DAYS = 3 * 365
MAD_SCALE = 1.4826  # consistency with normal distribution


def mad_score(value: float, history: np.ndarray) -> float:
    """Robust z-score: (x - median) / (MAD * 1.4826)."""
    history = history[~np.isnan(history)]
    if len(history) < 2:
        return 0.0
    median = np.median(history)
    mad = np.median(np.abs(history - median))
    if mad == 0:
        return 0.0
    return (value - median) / (mad * MAD_SCALE)


def mad_score_series(series: pd.Series, window: int = MAD_WINDOW_DAYS) -> pd.Series:
    """Скользящий MAD-score по ряду (для модулей М1–М5)."""
    values = series.astype(float)
    out = pd.Series(np.nan, index=series.index, dtype=float)

    for i in range(len(values)):
        start = max(0, i - window + 1)
        hist = values.iloc[start : i + 1].values
        if np.isnan(values.iloc[i]):
            continue
        out.iloc[i] = mad_score(float(values.iloc[i]), hist)

    return out
