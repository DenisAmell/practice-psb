"""Загрузка признаков для дашборда."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.features.schema import FEATURE_COLUMNS
from src.features.synthetic import generate_synthetic_features

try:
    from liquidity_sentinel import config as ls_config

    PROCESSED_DIR = ls_config.PROCESSED_DIR
    PROCESSED_FEATURES = PROCESSED_DIR / "features.parquet"
except ImportError:
    PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
    PROCESSED_FEATURES = PROCESSED_DIR / "features.parquet"


class FeaturesNotReadyError(FileNotFoundError):
    """Нет parquet и нет CSV для сборки признаков."""


def _read_parquet() -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED_FEATURES)
    if "date" in df.columns and not isinstance(df.index, pd.DatetimeIndex):
        df = df.set_index("date")
    df.index = pd.to_datetime(df.index)
    missing = set(FEATURE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"В parquet не хватает колонок: {sorted(missing)}")
    return df[FEATURE_COLUMNS].sort_index()


def _build_from_csv() -> pd.DataFrame:
    from src.pipeline.build_features import build_features

    return build_features()


def load_features(*, allow_synthetic: bool = False) -> pd.DataFrame:
    """
    Признаки для LSI (дашборд и скрипты).

    1. features.parquet — если есть
    2. иначе сборка из data/processed/*.csv
    3. иначе ошибка (или синтетика только при allow_synthetic=True, для demo)
    """
    if PROCESSED_FEATURES.exists():
        return _read_parquet()

    try:
        return _build_from_csv()
    except FileNotFoundError as exc:
        if allow_synthetic:
            return generate_synthetic_features()
        raise FeaturesNotReadyError(
            "Нет признаков для LSI: отсутствует features.parquet и нет CSV в "
            "data/processed/. Соберите данные на вкладке «Сбор данных» (онлайн) "
            "или `python -m liquidity_sentinel.cli`, затем нажмите "
            "«Пересобрать признаки», чтобы закэшировать."
        ) from exc


def data_source_label(features: pd.DataFrame | None = None) -> str:
    """Короткая подпись в сайдбаре LSI."""
    if features is not None and not features.empty:
        d0 = features.index.min().strftime("%d.%m.%Y")
        d1 = features.index.max().strftime("%d.%m.%Y")
        return f"Период: {d0} — {d1} · {len(features)} дн."
    if PROCESSED_FEATURES.exists():
        return "Признаки загружены"
    return "Признаки из CSV — нажмите «Пересобрать», чтобы закэшировать"
