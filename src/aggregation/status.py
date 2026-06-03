"""Пороги зон и статусы LSI."""

from enum import Enum


class LSIStatus(str, Enum):
    GREEN = "green"
    YELLOW = "yellow"
    RED = "red"


GREEN_MAX = 40.0
YELLOW_MAX = 70.0


def lsi_to_status(lsi: float) -> LSIStatus:
    if lsi < GREEN_MAX:
        return LSIStatus.GREEN
    if lsi < YELLOW_MAX:
        return LSIStatus.YELLOW
    return LSIStatus.RED


STATUS_LABELS = {
    LSIStatus.GREEN: "ЗЕЛЁНЫЙ",
    LSIStatus.YELLOW: "ЖЁЛТЫЙ",
    LSIStatus.RED: "КРАСНЫЙ",
}
