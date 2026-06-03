"""Реестр коллекторов данных по модулям системы."""
from __future__ import annotations

from .base import Collector, CollectResult
from .cbr import (
    CBRBankLiquidity,
    CBRKeyRate,
    CBRRepoAuctions,
    CBRRequiredReserves,
    CBRRuonia,
    CBRSors,
)
from .minfin import MinfinOFZAuctions
from .moex import MOEXBondIndices
from .roskazna import RoskaznaEKSDeposits
from .fns import FNSTaxCalendar

# Все коллекторы в порядке модулей M1..M5.
ALL_COLLECTORS: list[type[Collector]] = [
    CBRRequiredReserves,   # M1
    CBRRuonia,             # M1
    CBRKeyRate,            # M2
    CBRRepoAuctions,       # M2
    MinfinOFZAuctions,     # M3
    MOEXBondIndices,       # M3 (контекст)
    FNSTaxCalendar,        # M4
    RoskaznaEKSDeposits,   # M5
    CBRBankLiquidity,      # M5 / ground truth
    CBRSors,               # M5
]

# Группировка по источнику для опции --source.
BY_SOURCE: dict[str, list[type[Collector]]] = {
    "cbr": [CBRRequiredReserves, CBRRuonia, CBRKeyRate, CBRRepoAuctions,
            CBRBankLiquidity, CBRSors],
    "minfin": [MinfinOFZAuctions],
    "moex": [MOEXBondIndices],
    "fns": [FNSTaxCalendar],
    "roskazna": [RoskaznaEKSDeposits],
}

# По ключу коллектора.
BY_KEY: dict[str, type[Collector]] = {c.key: c for c in ALL_COLLECTORS}

__all__ = ["Collector", "CollectResult", "ALL_COLLECTORS", "BY_SOURCE", "BY_KEY"]
