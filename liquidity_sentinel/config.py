"""Конфигурация системы RU Liquidity Sentinel.

Все URL источников данных проверены на доступность. Здесь же — пути к каталогам
артефактов и параметры по умолчанию для сбора (период, окно нормализации).
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

# --- Каталоги ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"            # сырые ответы источников (html/xlsx/json)
PROCESSED_DIR = DATA_DIR / "processed"  # очищенные CSV, готовые к расчёту модулей

for _d in (RAW_DIR, PROCESSED_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Параметры сбора по умолчанию -------------------------------------------
# Полная история нужна для бэктеста стресс-эпизодов (дек.2014, фев.2022, авг.2023)
# и для скользящего окна MAD в 3 года.
DEFAULT_FROM = dt.date(2014, 1, 1)
DEFAULT_TO = dt.date.today()

# Общие HTTP-параметры
HTTP_TIMEOUT = 60
HTTP_RETRIES = 3
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

# --- Источники данных -------------------------------------------------------
# Ключ источника -> описание. URL с шаблонами {from}/{to}/{year} подставляются
# в соответствующих коллекторах.

CBR = {
    # M1 — усреднение обязательных резервов (прямая ссылка на Excel)
    "reserves_xlsx": "https://www.cbr.ru/vfs/hd_base/RReserves/required_reserves_table.xlsx",
    # M1 — RUONIA (дневной снапшот; история — из bliquidity/ground truth)
    "ruonia": "https://www.cbr.ru/hd_base/ruonia/",
    # M2 — ключевая ставка (поддерживает диапазон дат)
    "keyrate": "https://www.cbr.ru/hd_base/keyrate/?UniDbQuery.Posted=True&UniDbQuery.From={from}&UniDbQuery.To={to}",
    # M2 — итоги аукционов репо ЦБ (история ставок/объёмов по диапазону дат)
    "repo_history": "https://www.cbr.ru/hd_base/repo/?UniDbQuery.Posted=True&UniDbQuery.From={from}&UniDbQuery.To={to}",
    # M2 — снимок последнего аукциона репо (содержит объём спроса)
    "repo_latest": "https://www.cbr.ru/hd_base/repo/",
    # M5 / ground truth — структурная ликвидность банковского сектора (дневная)
    "bliquidity": "https://www.cbr.ru/hd_base/bliquidity/?UniDbQuery.Posted=True&UniDbQuery.From={from}&UniDbQuery.To={to}",
    # M5 — раздел СОРС «Привлечённые средства» (листинг ежемесячных Excel)
    "sors": "https://www.cbr.ru/statistics/bank_sector/sors/",
}

MINFIN = {
    # M3 — результаты аукционов ОФЗ (страница за год, кодировка cp1251).
    # id_4 меняется ежегодно; ключ — год -> id документа.
    "ofz_doc_by_year": {
        2026: "315131",
    },
    "ofz_url": "https://minfin.gov.ru/ru/document?id_4={doc_id}",
}

ROSKAZNA = {
    # M5 — размещение средств ЕКС на банковских депозитах.
    # Сайт использует российский УЦ -> проверка сертификата отключается в коллекторе.
    "eks_deposits": (
        "https://roskazna.gov.ru/finansovye-operacii/"
        "razmeshchenie-sredstv-edinogo-kaznachejskogo-scheta/"
        "razmeshchenie-sredstv-edinogo-kaznachejskogo-scheta-na-bankovskih-depozitah"
    ),
}

FNS = {
    # M4 — интерактивный календарь (короткий горизонт; для справки).
    "calendar": "https://www.nalog.gov.ru/rn77/calendar/",
    # M4 — Open Data: полный XML-календарь + архив релизов с 2014 г.
    "opendata_catalog": "https://www.nalog.gov.ru/opendata/7707329152-kalendar/",
    "opendata_base": "https://data.nalog.ru/opendata/7707329152-kalendar/",
}

MOEX = {
    # M3-контекст — индексы гособлигаций Мосбиржи (ISS API, JSON).
    # RGBI — ценовой индекс ОФЗ, RGBITR — индекс полной доходности.
    "iss_history": (
        "https://iss.moex.com/iss/history/engines/stock/markets/index/"
        "securities/{secid}.json?iss.meta=off&iss.only=history"
        "&from={from}&till={to}&start={start}"
    ),
    "indices": ["RGBI", "RGBITR"],
}

# Контакт (для README)
CONTACT = {
    "name": "Башлыков Никита Валерьевич",
    "telegram": "@Povid1o",
    "email": "bashlykovnv@mail.ru",
}
