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

ALL_COLLECTORS: list[type[Collector]] = [
    CBRRequiredReserves,
    CBRRuonia,
    CBRKeyRate,
    CBRRepoAuctions,
    MinfinOFZAuctions,
    MOEXBondIndices,
    FNSTaxCalendar,
    RoskaznaEKSDeposits,
    CBRBankLiquidity,
    CBRSors,
]

BY_SOURCE: dict[str, list[type[Collector]]] = {
    "cbr": [
        CBRRequiredReserves,
        CBRRuonia,
        CBRKeyRate,
        CBRRepoAuctions,
        CBRBankLiquidity,
        CBRSors,
    ],
    "minfin": [MinfinOFZAuctions],
    "moex": [MOEXBondIndices],
    "fns": [FNSTaxCalendar],
    "roskazna": [RoskaznaEKSDeposits],
}

BY_KEY: dict[str, type[Collector]] = {c.key: c for c in ALL_COLLECTORS}

__all__ = ["Collector", "CollectResult", "ALL_COLLECTORS", "BY_SOURCE", "BY_KEY"]
