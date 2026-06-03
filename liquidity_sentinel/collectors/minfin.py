"""Коллектор результатов аукционов ОФЗ (Минфин РФ) — вход модуля M3.

Страница Минфина отдаётся в кодировке cp1251; таблица имеет multiindex-заголовок
с устойчивыми числовыми кодами колонок (1..15), по которым и мапим имена.
"""
from __future__ import annotations

import pandas as pd

from .. import config, http, io_utils
from .base import Collector

# Код колонки (нижний уровень заголовка) -> машинное имя.
CODE_MAP = {
    "1": "auction_date",
    "2": "format",
    "3": "issue_code",
    "4": "security_type",
    "5": "maturity_date",
    "6": "days_to_maturity",
    "7": "offer_mln",            # объём предложения
    "8": "cutoff_price_pct",
    "9": "wavg_price_pct",
    "10": "cutoff_yield_pct",
    "11": "wavg_yield_pct",
    "12": "demand_mln",          # совокупный объём спроса по номиналу
    "13": "placement_mln",       # объём размещения по номиналу
    "14": "proceeds_mln",        # объём выручки
    "15": "satisfaction_ratio",
}
NUMERIC = ["days_to_maturity", "offer_mln", "cutoff_price_pct", "wavg_price_pct",
           "cutoff_yield_pct", "wavg_yield_pct", "demand_mln", "placement_mln",
           "proceeds_mln", "satisfaction_ratio"]


class MinfinOFZAuctions(Collector):
    key = "minfin_ofz"
    module = "M3"
    title = "Минфин: аукционы ОФЗ"

    def run(self):
        frames = []
        for year, doc_id in config.MINFIN["ofz_doc_by_year"].items():
            if year < self.date_from.year or year > self.date_to.year:
                continue
            url = config.MINFIN["ofz_url"].format(doc_id=doc_id)
            text = http.get_text(url, encoding="cp1251")
            io_utils.save_raw(f"minfin_ofz_{year}.html", text)

            tables = io_utils.read_html_tables(text)
            # Берём самую большую таблицу (результаты аукционов).
            raw = max(tables, key=lambda t: t.shape[0] * t.shape[1])
            codes = [str(c[-1]) if isinstance(c, tuple) else str(c) for c in raw.columns]
            raw.columns = codes
            keep = {c: CODE_MAP[c] for c in codes if c in CODE_MAP}
            df = raw[list(keep)].rename(columns=keep)
            df["source_year"] = year
            frames.append(df)

        if not frames:
            empty = pd.DataFrame(columns=list(CODE_MAP.values()))
            proc = io_utils.save_processed("m3_minfin_ofz.csv", empty)
            return empty, {"processed_path": proc, "note": "нет настроенных годов в диапазоне"}

        df = pd.concat(frames, ignore_index=True)
        df["auction_date"] = pd.to_datetime(df["auction_date"], errors="coerce")
        df["maturity_date"] = pd.to_datetime(df["maturity_date"], errors="coerce")
        for col in NUMERIC:
            if col in df.columns:
                df[col] = df[col].map(io_utils.parse_ru_number)
        df = df.dropna(subset=["auction_date"]).sort_values("auction_date").reset_index(drop=True)

        # Cover ratio ОФЗ = спрос / предложение (ключевой сигнал M3).
        if {"demand_mln", "offer_mln"}.issubset(df.columns):
            df["cover_ratio"] = df["demand_mln"] / df["offer_mln"]

        proc = io_utils.save_processed("m3_minfin_ofz.csv", df)
        return df, {"raw_path": str(config.RAW_DIR / f"minfin_ofz_{max(config.MINFIN['ofz_doc_by_year'])}.html"),
                    "processed_path": proc}
