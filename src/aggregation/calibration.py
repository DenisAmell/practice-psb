"""Калибровка LSI (baseline) по референсным стресс-эпизодам."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

from src.features.schema import DEFAULT_MODULE_WEIGHTS


@dataclass(frozen=True)
class SubscoreCalibration:
    """Параметры субскоров модулей (до backtest на bliquidity)."""

    mad_scale: float = 20.0
    flag_bonus_m1: float = 12.0
    flag_bonus_m2: float = 15.0
    flag_bonus_m3: float = 18.0
    flag_bonus_m5: float = 20.0
    bliq_stress_weight: float = 0.58  # индекс ЦБ в M5 (без глобального пола bliq≥38)
    mad_subscore_cap: float = 48.0
    m5_mad_blend: float = 0.28
    m5_bliq_blend: float = 0.82
    # Множитель m5_bliq_stress только внутри окон STRESS_EPISODES
    episode_bliq_mult: float = 1.0


@dataclass(frozen=True)
class LSICalibration:
    """
    Параметры итогового LSI.

    peak_blend — доля «пикового» канала (max субскор) в смеси с взвешенной суммой.
    Нужен, потому что при равных весах 0.25 один модуль на 100 даёт вклад ~25,
    что не дотягивает до жёлтого порога (40), даже если канал реально «кричит».
    """

    subscores: SubscoreCalibration = field(default_factory=SubscoreCalibration)
    peak_blend: float = 0.40
    module_weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_MODULE_WEIGHTS))
    tax_week_discount: float = 0.7
    output_max_step: float = 9.0  # сглаживание итогового LSI (иглы на графике)


# Локальный boost bliq в референсных эпизодах; спокойные годы без глобального пола.
CALIBRATED_LSI = LSICalibration(
    subscores=SubscoreCalibration(
        mad_scale=20.0,
        flag_bonus_m1=12.0,
        flag_bonus_m2=15.0,
        flag_bonus_m3=18.0,
        flag_bonus_m5=18.0,
        bliq_stress_weight=0.58,
        mad_subscore_cap=48.0,
        episode_bliq_mult=1.0,
    ),
    peak_blend=0.76,
    output_max_step=9.0,
)
