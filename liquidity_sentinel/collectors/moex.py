"""Коллектор индексов гособлигаций Мосбиржи (ISS API) — контекст модуля M3.

RGBI  — ценовой индекс ОФЗ Мосбиржи,
RGBITR — индекс полной доходности ОФЗ.
Поле YIELD даёт рыночную доходность ОФЗ для кросс-проверки сигналов M3.
ISS отдаёт данные постранично (по 100 строк) — пагинация через start.
"""
from __future__ import annotations

import pandas as pd

from .. import config, http, io_utils
from .base import Collector

WANT_COLS = ["TRADEDATE", "SECID", "CLOSE", "OPEN", "HIGH", "LOW", "YIELD", "DURATION", "VALUE"]


class MOEXBondIndices(Collector):
    key = "moex_rgbi"
    module = "M3"
    title = "Мосбиржа: индексы ОФЗ (RGBI/RGBITR)"

    def _fetch_index(self, secid: str) -> pd.DataFrame:
        rows: list[list] = []
        cols: list[str] = []
        start = 0
        while True:
            url = config.MOEX["iss_history"].format(
                secid=secid, **{"from": self.date_from.isoformat()},
                to=self.date_to.isoformat(), start=start)
            data = http.get(url).json()["history"]
            cols = data["columns"]
            chunk = data["data"]
            if not chunk:
                break
            rows.extend(chunk)
            start += len(chunk)
            if len(chunk) < 100:  # последняя страница
                break
        if not rows:
            return pd.DataFrame(columns=WANT_COLS)
        df = pd.DataFrame(rows, columns=cols)
        return df[[c for c in WANT_COLS if c in df.columns]]

    def run(self):
        frames = [self._fetch_index(s) for s in config.MOEX["indices"]]
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        if not df.empty:
            df = df.rename(columns={"TRADEDATE": "date", "SECID": "index",
                                    "CLOSE": "close", "YIELD": "yield_pct"})
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.dropna(subset=["date"]).sort_values(["index", "date"]).reset_index(drop=True)

        io_utils.save_raw("moex_indices.json", df.to_json(orient="records", force_ascii=False))
        proc = io_utils.save_processed("m3_moex_indices.csv", df)
        return df, {"processed_path": proc, "indices": config.MOEX["indices"]}
