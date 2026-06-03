"""Сервисный слой: запуск сбора и загрузка артефактов.

Используется и CLI, и дашбордом, чтобы логика выбора источников / чтения CSV
не дублировалась.
"""
from __future__ import annotations

import datetime as dt
import json

import pandas as pd

from . import config
from .collectors import ALL_COLLECTORS, BY_KEY, BY_SOURCE, CollectResult, Collector

# Человекочитаемые названия выходных CSV по ключу коллектора.
PROCESSED_FILES = {
    "cbr_reserves": "m1_cbr_reserves.csv",
    "cbr_ruonia": "m1_cbr_ruonia.csv",
    "cbr_keyrate": "m2_cbr_keyrate.csv",
    "cbr_repo": "m2_cbr_repo.csv",
    "minfin_ofz": "m3_minfin_ofz.csv",
    "moex_rgbi": "m3_moex_indices.csv",
    "fns_calendar": "m4_fns_calendar.csv",
    "roskazna_eks": "m5_roskazna_eks.csv",
    "cbr_bliquidity": "m5_cbr_bliquidity.csv",
    "cbr_sors": "m5_cbr_sors_files.csv",
}


def select_collectors(source: str = "all", key: str | None = None) -> list[type[Collector]]:
    """Выбор коллекторов по источнику или конкретному ключу."""
    if key:
        if key not in BY_KEY:
            raise ValueError(f"Неизвестный ключ: {key}")
        return [BY_KEY[key]]
    if source and source != "all":
        if source not in BY_SOURCE:
            raise ValueError(f"Неизвестный источник: {source}")
        return BY_SOURCE[source]
    return list(ALL_COLLECTORS)


def run_collectors(
    collectors: list[type[Collector]],
    date_from: dt.date,
    date_to: dt.date,
) -> list[CollectResult]:
    """Запускает коллекторы, возвращает результаты (сбой одного не роняет прочие)."""
    return [cls(date_from, date_to).collect() for cls in collectors]


def write_manifest(results: list[CollectResult], date_from: dt.date, date_to: dt.date) -> str:
    manifest = {
        "run_at": dt.datetime.now().isoformat(timespec="seconds"),
        "date_from": date_from.isoformat(),
        "date_to": date_to.isoformat(),
        "results": [r.to_dict() for r in results],
    }
    path = config.PROCESSED_DIR / "_manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


def load_manifest() -> dict | None:
    path = config.PROCESSED_DIR / "_manifest.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_processed(key_or_file: str, parse_dates: bool = True) -> pd.DataFrame | None:
    """Загружает очищенный CSV по ключу коллектора или имени файла."""
    fname = PROCESSED_FILES.get(key_or_file, key_or_file)
    path = config.PROCESSED_DIR / fname
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if parse_dates:
        for col in df.columns:
            if "date" in col.lower() or col in ("avg_period",):
                df[col] = pd.to_datetime(df[col], errors="coerce")
    return df
