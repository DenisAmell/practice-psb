"""Сборка features.parquet: коллекторы → модули → LSI-ready таблица."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from liquidity_sentinel import config as ls_config
from src.features.builder import FeatureBuilder
from src.features.schema import FEATURE_COLUMNS
from src.modules.io_loaders import daily_index_from, load_collector
from src.modules.m1_reserves import compute_m1
from src.modules.m2_repo import compute_m2
from src.modules.m3_ofz import compute_m3
from src.modules.m4_calendar import compute_m4
from src.modules.m5_treasury import compute_m5

FEATURES_PATH = ls_config.PROCESSED_DIR / "features.parquet"


def _has_any_data() -> bool:
    return load_collector("cbr_bliquidity") is not None or load_collector("cbr_repo") is not None


def build_features(daily_index: Optional[pd.DatetimeIndex] = None) -> pd.DataFrame:
    """Строит таблицу признаков из CSV в data/processed/."""
    if not _has_any_data():
        raise FileNotFoundError(
            "Нет CSV в data/processed/. Сначала соберите данные: "
            "python -m liquidity_sentinel.cli или дашборд → Сбор данных → Онлайн."
        )

    if daily_index is None:
        daily_index = daily_index_from(
            load_collector("cbr_bliquidity"),
            load_collector("cbr_repo"),
            load_collector("cbr_reserves"),
            load_collector("minfin_ofz"),
            load_collector("fns_calendar"),
        )

    builder = FeatureBuilder(date_index=daily_index)
    builder.register("m1", compute_m1(daily_index))
    builder.register("m2", compute_m2(daily_index))
    builder.register("m3", compute_m3(daily_index))
    builder.register("m4", compute_m4(daily_index))
    builder.register("m5", compute_m5(daily_index))

    features = builder.build()
    # Сгладить пропуски между событиями (аукционы, месячные периоды)
    mad_cols = [c for c in FEATURE_COLUMNS if "mad" in c]
    features[mad_cols] = features[mad_cols].ffill(limit=90)
    return features


def save_features(path: Optional[Path] = None) -> Path:
    path = path or FEATURES_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    df = build_features()
    df.to_parquet(path)
    return path
