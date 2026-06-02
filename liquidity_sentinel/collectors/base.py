"""Базовый класс коллектора и структура результата сбора."""
from __future__ import annotations

import datetime as dt
import logging
import traceback
from dataclasses import dataclass, field, asdict
from typing import Optional

import pandas as pd

log = logging.getLogger("rls.collect")


@dataclass
class CollectResult:
    """Итог работы одного коллектора — для манифеста и сводки в CLI."""
    key: str                      # машинный ключ источника
    module: str                   # к какому модулю относится (M1..M5/GT)
    title: str                    # человекочитаемое название
    status: str = "pending"       # ok | empty | error
    rows: int = 0                 # строк в очищенном датасете
    raw_path: Optional[str] = None
    processed_path: Optional[str] = None
    error: Optional[str] = None
    finished_at: Optional[str] = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class Collector:
    """Базовый коллектор. Наследники реализуют run() -> (df, extra)."""

    key: str = "base"
    module: str = "?"
    title: str = "Базовый коллектор"

    def __init__(self, date_from: dt.date, date_to: dt.date):
        self.date_from = date_from
        self.date_to = date_to

    # --- API -----------------------------------------------------------------
    def run(self) -> tuple[pd.DataFrame, dict]:
        """Скачать + распарсить + сохранить. Возвращает (очищенный df, extra-инфо).

        Сохранение сырых данных и processed-CSV выполняет сам коллектор внутри run()
        (так как формат raw различается: html/xlsx/json)."""
        raise NotImplementedError

    def collect(self) -> CollectResult:
        """Обёртка с обработкой ошибок — один источник не должен ронять остальные."""
        res = CollectResult(key=self.key, module=self.module, title=self.title)
        try:
            df, extra = self.run()
            res.rows = int(len(df)) if df is not None else 0
            res.status = "ok" if res.rows > 0 else "empty"
            res.extra = extra or {}
            res.raw_path = res.extra.pop("raw_path", None)
            res.processed_path = res.extra.pop("processed_path", None)
            log.info("[%s] %s -> %s (%d строк)", self.module, self.key, res.status, res.rows)
        except Exception as exc:  # noqa: BLE001 — изолируем сбой источника
            res.status = "error"
            res.error = f"{type(exc).__name__}: {exc}"
            log.warning("[%s] %s -> ОШИБКА: %s", self.module, self.key, res.error)
            log.debug(traceback.format_exc())
        res.finished_at = dt.datetime.now().isoformat(timespec="seconds")
        return res
