"""Коллектор размещений средств ЕКС на банковских депозитах (Росказна) — вход M5.

Сайт roskazna.gov.ru использует сертификат российского УЦ, поэтому проверка TLS
отключается (verify=False). Структура страницы нестабильна, поэтому коллектор
сохраняет сырой HTML и извлекает все найденные табличные данные best-effort.
"""
from __future__ import annotations

import pandas as pd

from .. import config, http, io_utils
from .base import Collector


class RoskaznaEKSDeposits(Collector):
    key = "roskazna_eks"
    module = "M5"
    title = "Росказна: размещение ЕКС на депозитах"

    def run(self):
        text = http.get_text(config.ROSKAZNA["eks_deposits"], verify=False)
        raw_path = io_utils.save_raw("roskazna_eks.html", text)

        # Best-effort: вытащить любые таблицы со страницы раздела.
        try:
            tables = io_utils.read_html_tables(text)
        except ValueError:
            tables = []

        if tables:
            df = max(tables, key=lambda t: t.shape[0] * t.shape[1])
            df.columns = [str(c) for c in df.columns]
        else:
            df = pd.DataFrame()

        proc = io_utils.save_processed("m5_roskazna_eks.csv", df)
        note = ("таблицы найдены" if tables
                else "табличные данные не распознаны — раздел публикует операции "
                     "в виде отдельных документов/вложений; сохранён сырой HTML")
        return df, {"raw_path": raw_path, "processed_path": proc,
                    "tables_found": len(tables), "note": note}
