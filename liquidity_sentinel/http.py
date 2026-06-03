"""HTTP-слой: единая сессия с ретраями и утилиты загрузки.

Часть источников (Росказна) использует сертификаты российского УЦ, которые
не входят в стандартный bundle certifi, поэтому для них допускается отключение
проверки TLS (verify=False) — данные публичные, риск приемлем.
"""
from __future__ import annotations

import logging
import urllib3
from requests import Response, Session
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from . import config

log = logging.getLogger("rls.http")

# Гасим предупреждение о небезопасном запросе для источников с российским УЦ.
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def build_session() -> Session:
    """Сессия requests с автоматическими повторами на сетевые/5xx ошибки."""
    session = Session()
    retry = Retry(
        total=config.HTTP_RETRIES,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "HEAD"),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": config.USER_AGENT})
    return session


_SESSION: Session | None = None


def session() -> Session:
    global _SESSION
    if _SESSION is None:
        _SESSION = build_session()
    return _SESSION


def get(url: str, *, verify: bool = True, timeout: int | None = None) -> Response:
    """GET с логированием и контролем статуса."""
    timeout = timeout or config.HTTP_TIMEOUT
    log.debug("GET %s", url)
    resp = session().get(url, verify=verify, timeout=timeout)
    resp.raise_for_status()
    return resp


def get_bytes(url: str, *, verify: bool = True) -> bytes:
    return get(url, verify=verify).content


def get_text(url: str, *, verify: bool = True, encoding: str | None = None) -> str:
    """Текст ответа. Если задан encoding — декодируем принудительно (cp1251 и т.п.)."""
    resp = get(url, verify=verify)
    if encoding:
        return resp.content.decode(encoding, errors="replace")
    return resp.text
