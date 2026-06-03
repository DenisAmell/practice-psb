"""Сборка единой таблицы признаков из выходов модулей."""

from __future__ import annotations

from typing import Dict, Iterable, Optional

import pandas as pd

from src.features.schema import DEFAULT_FEATURES, FEATURE_COLUMNS


class FeatureBuilder:
    """Объединяет частичные выходы модулей в таблицу для агрегатора."""

    def __init__(self, date_index: Optional[pd.DatetimeIndex] = None) -> None:
        self._frames: Dict[str, pd.DataFrame] = {}
        self._date_index = date_index

    def register(self, module: str, frame: pd.DataFrame) -> None:
        """frame: index=date (DatetimeIndex), columns — подмножество FEATURE_COLUMNS."""
        if not isinstance(frame.index, pd.DatetimeIndex):
            frame = frame.copy()
            frame.index = pd.to_datetime(frame.index)
        unknown = set(frame.columns) - set(FEATURE_COLUMNS)
        if unknown:
            raise ValueError(f"Неизвестные колонки модуля {module}: {unknown}")
        self._frames[module] = frame.sort_index()

    def build(self) -> pd.DataFrame:
        if not self._frames and self._date_index is None:
            raise ValueError("Нет данных: зарегистрируйте модули или задайте date_index")

        if self._frames:
            merged = merge_module_frames(self._frames.values())
        else:
            merged = pd.DataFrame(index=self._date_index)

        for col, default in DEFAULT_FEATURES.items():
            if col not in merged.columns:
                merged[col] = default
            else:
                merged[col] = merged[col].fillna(default)

        return merged[FEATURE_COLUMNS].sort_index()


def merge_module_frames(frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Outer join нескольких фреймов модулей по дате."""
    result: Optional[pd.DataFrame] = None
    for frame in frames:
        part = frame.sort_index()
        if result is None:
            result = part
        else:
            result = result.join(part, how="outer", rsuffix="_dup")
            dup_cols = [c for c in result.columns if c.endswith("_dup")]
            result = result.drop(columns=dup_cols)
    if result is None:
        return pd.DataFrame(columns=FEATURE_COLUMNS)
    return result
