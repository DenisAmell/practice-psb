"""Контракт признаков для агрегационного слоя LSI."""

from typing import Dict, List

# --- M1: усреднение обязательных резервов ---
M1_COLUMNS = [
    "m1_mad_spread",
    "m1_mad_ruonia",
    "m1_flag_end_of_period",
]

# --- M2: аукционы репо ЦБ ---
M2_COLUMNS = [
    "m2_mad_cover",
    "m2_mad_rate_spread",
    "m2_flag_demand",
]

# --- M3: размещение ОФЗ ---
M3_COLUMNS = [
    "m3_mad_cover",
    "m3_mad_yield_spread",
    "m3_flag_nedospros",
    "m3_flag_perespros",
]

# --- M4: налоговый период (Seasonal_Factor — мультипликатор, не суммируется) ---
M4_COLUMNS = [
    "m4_tax_week",
    "m4_end_of_month",
    "m4_end_of_quarter",
    "m4_seasonal_factor",
]

# --- M5: средства федерального казначейства ---
M5_COLUMNS = [
    "m5_mad_cb",
    "m5_mad_roskazna",
    "m5_flag_budget_drain",
    "m5_bliq_stress",  # дневной индекс дефицита ликвидности ЦБ (0–100), канал M5
]

FEATURE_COLUMNS: List[str] = (
    M1_COLUMNS + M2_COLUMNS + M3_COLUMNS + M4_COLUMNS + M5_COLUMNS
)

MODULE_GROUPS: Dict[str, List[str]] = {
    "m1": M1_COLUMNS,
    "m2": M2_COLUMNS,
    "m3": M3_COLUMNS,
    "m4": M4_COLUMNS,
    "m5": M5_COLUMNS,
}

# Нейтральные значения, пока модуль не подключён
DEFAULT_FEATURES: Dict[str, float] = {
    "m1_mad_spread": 0.0,
    "m1_mad_ruonia": 0.0,
    "m1_flag_end_of_period": 0.0,
    "m2_mad_cover": 0.0,
    "m2_mad_rate_spread": 0.0,
    "m2_flag_demand": 0.0,
    "m3_mad_cover": 0.0,
    "m3_mad_yield_spread": 0.0,
    "m3_flag_nedospros": 0.0,
    "m3_flag_perespros": 0.0,
    "m4_tax_week": 0.0,
    "m4_end_of_month": 0.0,
    "m4_end_of_quarter": 0.0,
    "m4_seasonal_factor": 1.0,
    "m5_mad_cb": 0.0,
    "m5_mad_roskazna": 0.0,
    "m5_flag_budget_drain": 0.0,
    "m5_bliq_stress": 0.0,
}

# Равные веса М1/М2/М3/М5 (М4 — только мультипликатор seasonal_factor).
# Баллы в PDF (15/20/15/10/30) — оценка проекта на защите, не коэффициенты LSI.
# Частота данных (ежедневно / 2× в неделю / ежемесячно) учитывается внутри
# модулей (MAD, forward-fill, даты), а не через разные веса в агрегации.
DEFAULT_MODULE_WEIGHTS: Dict[str, float] = {
    "m1": 0.25,
    "m2": 0.25,
    "m3": 0.25,
    "m5": 0.25,
}

# Модули, чей вес снижается в налоговую неделю (снижение двойного счёта, М4)
TAX_WEEK_DISCOUNT_MODULES = ("m1", "m2", "m5")
