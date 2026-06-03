"""Парсинг налогового календаря ФНС (M4) — Open Data XML.

Основной источник: https://www.nalog.gov.ru/opendata/7707329152-kalendar/
Архив XML-релизов с 2014 г.; для backtest с 2022 г. — официальные данные ФНС.
До 2022 / пропуски в архиве — упрощённый fallback (конец месяца).
"""
from __future__ import annotations

import datetime as dt
import json
import re
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .. import config, http, io_utils
from .base import Collector

_INDEX_CACHE = config.PROCESSED_DIR / "fns_year_index.json"

_MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

_TYPE_KEYWORDS = {
    "vat": ("ндс", "налог на добавленную"),
    "enp": ("енп", "единый налоговый платеж", "единый налогов"),
    "profit": ("прибыл", "налог на прибыль"),
    "insurance": ("страхов", "взнос"),
    "excise": ("акциз",),
    "property": ("имуществ",),
}

_MAJOR_TYPES = {"vat", "enp", "profit", "insurance"}

_OPENDATA_XML_RE = re.compile(
    r"https://data\.nalog\.ru/opendata/7707329152-kalendar/data-[^\s\"<>]+\.xml"
)
_RELEASE_DATE_RE = re.compile(r"data-(\d{8})-structure-")


def _normalize_title(title: str) -> str:
    text = re.sub(r"<[^>]+>", " ", title)
    return re.sub(r"\s+", " ", text).strip().lower()


def _classify_event(title: str) -> Tuple[str, bool]:
    t = _normalize_title(title)
    for etype, keys in _TYPE_KEYWORDS.items():
        if any(k in t for k in keys):
            return etype, etype in _MAJOR_TYPES
    return "other", False


def _clean_xml_text(text: str) -> str:
    end = text.find("</calendar>")
    if end != -1:
        return text[: end + len("</calendar>")]
    return text


def _release_sort_key(url: str) -> int:
    m = _RELEASE_DATE_RE.search(url)
    if not m:
        return 0
    raw = m.group(1)
    # опечатка в одном релизе: data-30122020 → 20201230
    if raw.startswith("3012"):
        raw = "2020" + raw[4:]
    return int(raw)


def discover_opendata_urls(catalog_text: str) -> List[str]:
    return sorted(set(_OPENDATA_XML_RE.findall(catalog_text)), key=_release_sort_key)


def _titles_from_day(day_el: ET.Element) -> List[str]:
    strongs = day_el.findall(".//strong")
    if strongs:
        titles = [re.sub(r"\s+", " ", "".join(s.itertext()).strip()) for s in strongs]
        return [t for t in titles if t]
    text = re.sub(r"\s+", " ", "".join(day_el.itertext()).strip())
    return [text] if text else ["Налоговое событие"]


def parse_opendata_xml(text: str, calendar_year: Optional[int] = None) -> pd.DataFrame:
    """Парсит XML-календарь ФНС."""
    root = ET.fromstring(_clean_xml_text(text))
    records: List[dict] = []

    for year_el in root.findall("year"):
        y = int(year_el.get("index", 0))
        for month_el in year_el.findall("month"):
            m = _MONTHS.get((month_el.get("name") or "").lower(), 0)
            if not m:
                continue
            for day_el in month_el.findall("day"):
                if day_el.get("type") != "event":
                    continue
                d = int(day_el.get("num", 0))
                if not d:
                    continue
                if calendar_year is not None and y != calendar_year:
                    continue
                try:
                    payment_date = dt.date(y, m, d)
                except ValueError:
                    continue
                for title in _titles_from_day(day_el):
                    etype, is_major = _classify_event(title)
                    records.append(
                        {
                            "payment_date": payment_date,
                            "event_type": etype,
                            "title": title[:500],
                            "is_major": is_major,
                            "source": "opendata",
                        }
                    )

    if not records:
        return pd.DataFrame(
            columns=["payment_date", "event_type", "title", "is_major", "source"]
        )

    df = pd.DataFrame(records)
    df["payment_date"] = pd.to_datetime(df["payment_date"])
    return df.drop_duplicates(subset=["payment_date", "event_type", "title"]).sort_values(
        "payment_date"
    )


def _fetch_xml(url: str) -> str:
    """XML ФНС в windows-1251 (см. <?xml encoding=...?>)."""
    return http.get_text(url, encoding="cp1251")


def _event_counts(text: str) -> Dict[int, int]:
    root = ET.fromstring(_clean_xml_text(text))
    counts: Dict[int, int] = {}
    for year_el in root.findall("year"):
        y = int(year_el.get("index", 0))
        counts[y] = sum(
            1
            for m in year_el.findall("month")
            for d in m.findall("day")
            if d.get("type") == "event"
        )
    return counts


def build_year_index(urls: List[str], use_cache: bool = True) -> Dict[int, str]:
    """Календарный год → лучший XML-релиз (больше event-дней, новее публикация)."""
    if use_cache and _INDEX_CACHE.exists():
        try:
            cached = json.loads(_INDEX_CACHE.read_text(encoding="utf-8"))
            if cached.get("urls") == urls:
                return {int(k): v for k, v in cached["year_index"].items()}
        except (json.JSONDecodeError, KeyError, ValueError):
            pass

    best: Dict[int, Tuple[str, int, int]] = {}
    for url in urls:
        counts = _event_counts(_fetch_xml(url))
        release_key = _release_sort_key(url)
        for year, cnt in counts.items():
            prev = best.get(year)
            if prev is None or cnt > prev[1] or (cnt == prev[1] and release_key > prev[2]):
                best[year] = (url, cnt, release_key)

    year_index = {year: item[0] for year, item in best.items()}
    _INDEX_CACHE.write_text(
        json.dumps(
            {"urls": urls, "year_index": year_index, "built_at": dt.datetime.now().isoformat()},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return year_index


def _minimal_fallback_year(year: int) -> List[dict]:
    """Упрощённый календарь для лет без XML (нет в архиве ФНС)."""
    rows: List[dict] = []
    for month in range(1, 13):
        for day in (25, 28):
            try:
                d = dt.date(year, month, day)
            except ValueError:
                continue
            rows.append(
                {
                    "payment_date": d,
                    "event_type": "enp" if day == 28 else "vat",
                    "title": f"Типовая дата (fallback) {d.isoformat()}",
                    "is_major": True,
                    "source": "fallback",
                }
            )
    return rows


def build_calendar(
    date_from: dt.date,
    date_to: dt.date,
    year_index: Dict[int, str],
    xml_cache: Optional[Dict[str, str]] = None,
) -> Tuple[pd.DataFrame, dict]:
    """Собирает календарь из Open Data XML; fallback только для дыр в архиве."""
    if xml_cache is None:
        xml_cache = {}
    frames: List[pd.DataFrame] = []
    meta = {"years_opendata": [], "years_fallback": [], "files_used": []}

    for year in range(date_from.year, date_to.year + 1):
        url = year_index.get(year)
        if url:
            if url not in xml_cache:
                xml_cache[url] = _fetch_xml(url)
            df = parse_opendata_xml(xml_cache[url], calendar_year=year)
            if not df.empty:
                frames.append(df)
                meta["years_opendata"].append(year)
                if url not in meta["files_used"]:
                    meta["files_used"].append(url)
                continue
        rows = _minimal_fallback_year(year)
        if rows:
            fb = pd.DataFrame(rows)
            fb["payment_date"] = pd.to_datetime(fb["payment_date"])
            frames.append(fb)
            meta["years_fallback"].append(year)

    if not frames:
        empty = pd.DataFrame(
            columns=["payment_date", "event_type", "title", "is_major", "source"]
        )
        return empty, meta

    df = pd.concat(frames, ignore_index=True)
    mask = (df["payment_date"].dt.date >= date_from) & (df["payment_date"].dt.date <= date_to)
    df = df.loc[mask].sort_values("payment_date").reset_index(drop=True)
    return df, meta


class FNSTaxCalendar(Collector):
    key = "fns_calendar"
    module = "M4"
    title = "ФНС: налоговый календарь (Open Data)"

    def run(self):
        catalog_url = config.FNS["opendata_catalog"]
        catalog_text = http.get_text(catalog_url)
        raw_path = io_utils.save_raw("fns_opendata_catalog.html", catalog_text)

        urls = discover_opendata_urls(catalog_text)
        if not urls:
            raise RuntimeError("Не найдены XML-релизы на странице Open Data ФНС")

        year_index = build_year_index(urls)
        xml_cache: Dict[str, str] = {}
        df, meta = build_calendar(self.date_from, self.date_to, year_index, xml_cache)

        # сохранить один пример XML для аудита
        if meta["files_used"]:
            io_utils.save_raw("fns_calendar_sample.xml", xml_cache[meta["files_used"][0]])

        proc = io_utils.save_processed("m4_fns_calendar.csv", df)
        return df, {
            "raw_path": raw_path,
            "processed_path": proc,
            "opendata_releases": len(urls),
            "indexed_years": sorted(year_index.keys()),
            **meta,
        }
