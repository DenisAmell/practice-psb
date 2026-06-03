"""Утилиты: парсинг русских чисел, нормализация HTML, сохранение артефактов."""
from __future__ import annotations

import io
import logging
import re

import pandas as pd

from . import config

log = logging.getLogger("rls.io")

# Пробелы-разделители разрядов, встречающиеся в данных ЦБ/Минфина.
_SPACES = ("\xa0", " ", " ", " ")


def clean_html_text(text: str) -> str:
    """Заменяет неразрывные/узкие пробелы обычными, чтобы read_html корректно
    распознал десятичную запятую и разделители разрядов."""
    for sp in _SPACES[:-1]:
        text = text.replace(sp, " ")
    return text


def parse_ru_number(value) -> float | None:
    """'5 765 634,8' -> 5765634.8; '14,50' -> 14.5; пусто/'-' -> None."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if s in ("", "-", "—", "n/a", "нет", "x"):
        return None
    for sp in _SPACES:
        s = s.replace(sp, "")
    s = s.replace(",", ".")
    s = re.sub(r"[^0-9.\-]", "", s)
    if s in ("", "-", ".", "-."):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def read_html_tables(text: str, **kwargs) -> list[pd.DataFrame]:
    """read_html с настройками под российский формат чисел (запятая, пробел-разряд)."""
    kwargs.setdefault("decimal", ",")
    kwargs.setdefault("thousands", " ")
    return pd.read_html(io.StringIO(clean_html_text(text)), **kwargs)


# --- Сохранение артефактов ---------------------------------------------------

def save_raw(name: str, content: bytes | str) -> str:
    """Сохраняет сырой ответ источника в data/raw. Возвращает путь."""
    path = config.RAW_DIR / name
    mode = "wb" if isinstance(content, bytes) else "w"
    enc = None if isinstance(content, bytes) else "utf-8"
    with open(path, mode, encoding=enc) as f:
        f.write(content)
    log.debug("raw -> %s (%d)", path.name, len(content))
    return str(path)


def save_processed(name: str, df: pd.DataFrame) -> str:
    """Сохраняет очищенный DataFrame в data/processed как UTF-8 CSV. Возвращает путь."""
    path = config.PROCESSED_DIR / name
    df.to_csv(path, index=False, encoding="utf-8-sig")
    log.debug("processed -> %s (%d rows)", path.name, len(df))
    return str(path)
