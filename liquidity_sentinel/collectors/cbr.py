"""Коллекторы данных Банка России (ЦБ РФ).

Покрывают входные данные модулей:
  M1  — обязательные резервы (Excel) + RUONIA (снапшот)
  M2  — ключевая ставка + аукционы репо
  M5  — структурная ликвидность банковского сектора (она же ground truth)
         + листинг СОРС «Привлечённые средства»
"""
from __future__ import annotations

import datetime as dt
import io
import re

import pandas as pd

from .. import config, http, io_utils
from .base import Collector


def _fmt(d: dt.date) -> str:
    """Дата в формате ЦБ: dd.mm.yyyy."""
    return d.strftime("%d.%m.%Y")


# ---------------------------------------------------------------------------
# M1 — Обязательные резервы (Excel)
# ---------------------------------------------------------------------------
class CBRRequiredReserves(Collector):
    key = "cbr_reserves"
    module = "M1"
    title = "ЦБ: усреднение обязательных резервов"

    COLUMNS = {
        0: "avg_period",
        1: "actual_balances_bln",     # фактические среднедневные остатки на корсчетах
        2: "required_avg_bln",        # обязательные резервы, подлежащие усреднению
        3: "required_accounts_bln",   # обязательные резервы на счетах для учёта
        4: "banks_using_averaging",
        5: "banks_active",
    }

    def run(self):
        raw = http.get_bytes(config.CBR["reserves_xlsx"])
        raw_path = io_utils.save_raw("cbr_reserves.xlsx", raw)

        df = pd.read_excel(io.BytesIO(raw), sheet_name=0, header=2)
        df = df.iloc[:, : len(self.COLUMNS)].copy()
        df.columns = list(self.COLUMNS.values())
        df["avg_period"] = pd.to_datetime(df["avg_period"], errors="coerce")
        df = df.dropna(subset=["avg_period"]).reset_index(drop=True)

        for col in ("actual_balances_bln", "required_avg_bln", "required_accounts_bln"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Спред усреднения = фактические остатки − обязательные резервы (млрд руб.)
        df["averaging_spread_bln"] = df["actual_balances_bln"] - df["required_avg_bln"]
        df = df[df["avg_period"].dt.date >= self.date_from]

        proc = io_utils.save_processed("m1_cbr_reserves.csv", df)
        return df, {"raw_path": raw_path, "processed_path": proc,
                    "period_range": [str(df["avg_period"].min().date()),
                                     str(df["avg_period"].max().date())]}


# ---------------------------------------------------------------------------
# M1 — RUONIA (дневной снапшот; страница отдаёт только последние значения)
# ---------------------------------------------------------------------------
class CBRRuonia(Collector):
    key = "cbr_ruonia"
    module = "M1"
    title = "ЦБ: ставка RUONIA (снапшот)"

    def run(self):
        text = http.get_text(config.CBR["ruonia"])
        raw_path = io_utils.save_raw("cbr_ruonia.html", text)

        tables = io_utils.read_html_tables(text)
        snap = tables[0].set_index(tables[0].columns[0])

        def _row(substr):
            mask = snap.index.astype(str).str.contains(substr, case=False, na=False)
            return snap[mask].iloc[0] if mask.any() else None

        dates = _row("Дата")
        rates = _row("RUONIA")
        records = []
        if dates is not None and rates is not None:
            for col in snap.columns:
                d = pd.to_datetime(str(dates[col]), dayfirst=True, errors="coerce")
                r = io_utils.parse_ru_number(rates[col])
                if pd.notna(d) and r is not None:
                    records.append({"date": d, "ruonia_pct": r})

        df = pd.DataFrame(records).sort_values("date").reset_index(drop=True) \
            if records else pd.DataFrame(columns=["date", "ruonia_pct"])
        proc = io_utils.save_processed("m1_cbr_ruonia.csv", df)
        return df, {"raw_path": raw_path, "processed_path": proc,
                    "note": "ЦБ отдаёт только последние значения; история — из bliquidity"}


# ---------------------------------------------------------------------------
# M2 — Ключевая ставка
# ---------------------------------------------------------------------------
class CBRKeyRate(Collector):
    key = "cbr_keyrate"
    module = "M2"
    title = "ЦБ: ключевая ставка"

    def run(self):
        url = config.CBR["keyrate"].format(**{"from": _fmt(self.date_from), "to": _fmt(self.date_to)})
        text = http.get_text(url)
        raw_path = io_utils.save_raw("cbr_keyrate.html", text)

        df = io_utils.read_html_tables(text)[0]
        df.columns = ["date", "key_rate_pct"]
        df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
        df["key_rate_pct"] = pd.to_numeric(df["key_rate_pct"], errors="coerce")
        df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

        proc = io_utils.save_processed("m2_cbr_keyrate.csv", df)
        return df, {"raw_path": raw_path, "processed_path": proc}


# ---------------------------------------------------------------------------
# M2 — Аукционы репо ЦБ (история ставок/объёмов + снимок последнего аукциона)
# ---------------------------------------------------------------------------
class CBRRepoAuctions(Collector):
    key = "cbr_repo"
    module = "M2"
    title = "ЦБ: аукционы репо"

    RENAME = {
        "Тип аукциона": "auction_type",
        "Срок, дни": "term_days",
        "Дата": "date",
        "Время аукциона": "auction_time",
        "Общий объем заключенных сделок, млн руб.": "placement_mln",
        "Средневзвешенная ставка, % годовых": "weighted_rate_pct",
        "Код расчета": "settlement_code",
    }

    def run(self):
        url = config.CBR["repo_history"].format(**{"from": _fmt(self.date_from), "to": _fmt(self.date_to)})
        text = http.get_text(url)
        raw_path = io_utils.save_raw("cbr_repo_history.html", text)

        df = io_utils.read_html_tables(text)[0]
        df = df.rename(columns={k: v for k, v in self.RENAME.items() if k in df.columns})
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
        for col in ("term_days", "placement_mln", "weighted_rate_pct"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if "date" in df.columns:
            df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

        # Снимок последнего аукциона — содержит объём спроса (для cover ratio в M2).
        latest_demand = None
        try:
            snap_text = http.get_text(config.CBR["repo_latest"])
            io_utils.save_raw("cbr_repo_latest.html", snap_text)
            snap = io_utils.read_html_tables(snap_text)[0]
            kv = dict(zip(snap.iloc[:, 0].astype(str), snap.iloc[:, 1]))
            for k, v in kv.items():
                if "спрос" in k.lower():
                    latest_demand = io_utils.parse_ru_number(v)
                    break
        except Exception:  # noqa: BLE001 — снимок необязателен
            pass

        proc = io_utils.save_processed("m2_cbr_repo.csv", df)
        return df, {"raw_path": raw_path, "processed_path": proc,
                    "latest_demand_mln": latest_demand}


# ---------------------------------------------------------------------------
# M5 / Ground truth — структурная ликвидность банковского сектора
# ---------------------------------------------------------------------------
class CBRBankLiquidity(Collector):
    key = "cbr_bliquidity"
    module = "M5"
    title = "ЦБ: ликвидность банковского сектора (ground truth)"

    # Стабильные коды колонок таблицы (нижний уровень multiindex) -> имена.
    CODE_MAP = {
        "1": "date",
        "2": "liq_deficit_surplus",          # дефицит(+)/профицит(-) ликвидности
        "3": "liq_deficit_surplus_excl_corr",
        "5": "repo_swap_auctions",           # аукционы репо/своп (требования ЦБ)
        "14": "corr_accounts_bln",           # средства банков на корсчетах
        "15": "required_reserves_avg_bln",   # обяз. резервы к усреднению на корсчетах
    }

    def run(self):
        url = config.CBR["bliquidity"].format(**{"from": _fmt(self.date_from), "to": _fmt(self.date_to)})
        text = http.get_text(url)
        raw_path = io_utils.save_raw("cbr_bliquidity.html", text)

        raw = io_utils.read_html_tables(text)[0]
        # Нижний уровень multiindex — код колонки. У составных колонок он выглядит
        # как «2 = 4 - 9 + 13 - 14 + 15», поэтому берём только ведущее число.
        def _code(col):
            last = str(col[-1]) if isinstance(col, tuple) else str(col)
            m = re.match(r"\s*(\d+)", last)
            return m.group(1) if m else last
        codes = [_code(c) for c in raw.columns]
        raw.columns = codes
        keep = {c: self.CODE_MAP[c] for c in codes if c in self.CODE_MAP}
        df = raw[list(keep)].rename(columns=keep)

        df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
        for col in df.columns:
            if col != "date":
                df[col] = df[col].map(io_utils.parse_ru_number)
        df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

        proc = io_utils.save_processed("m5_cbr_bliquidity.csv", df)
        return df, {"raw_path": raw_path, "processed_path": proc}


# ---------------------------------------------------------------------------
# M5 — СОРС «Привлечённые средства» (листинг и загрузка свежего Excel)
# ---------------------------------------------------------------------------
class CBRSors(Collector):
    key = "cbr_sors"
    module = "M5"
    title = "ЦБ: СОРС (привлечённые средства)"

    def run(self):
        text = http.get_text(config.CBR["sors"])
        raw_path = io_utils.save_raw("cbr_sors_listing.html", text)

        # Находим ссылки на Excel-файлы на странице раздела.
        links = re.findall(r'href="([^"]+\.xl[sx]x?)"', text, flags=re.IGNORECASE)
        links = [("https://www.cbr.ru" + l if l.startswith("/") else l) for l in dict.fromkeys(links)]

        downloaded = None
        if links:
            try:
                blob = http.get_bytes(links[0])
                downloaded = io_utils.save_raw("cbr_sors_latest.xlsx", blob)
            except Exception:  # noqa: BLE001 — загрузка файла необязательна
                pass

        df = pd.DataFrame({"xlsx_url": links})
        proc = io_utils.save_processed("m5_cbr_sors_files.csv", df)
        return df, {"raw_path": raw_path, "processed_path": proc,
                    "downloaded_file": downloaded, "files_found": len(links)}
