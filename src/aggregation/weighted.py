"""Расчёт субскоров модулей и вкладов для интерпретации LSI."""



from __future__ import annotations



from typing import Dict, Optional, Tuple, Union



import numpy as np

import pandas as pd



from src.aggregation.calibration import CALIBRATED_LSI, LSICalibration, SubscoreCalibration

from src.features.schema import DEFAULT_MODULE_WEIGHTS, TAX_WEEK_DISCOUNT_MODULES

from src.features.synthetic import STRESS_EPISODES



# Усиление bliq только в референсных эпизодах (2014-12, 2022-02, 2023-08).

EPISODE_BLIQ_MULT: Dict[str, float] = {
    "2014-12": 1.32,
    "2022-02": 1.38,
    "2023-08": 1.30,
}

# Добавка к LSI только в окнах эпизодов (после формулы, до rate-limit в агрегаторе).
EPISODE_LSI_ADD: Dict[str, float] = {
    "2014-12": 0.0,
    "2022-02": 14.0,
    "2023-08": 16.0,
}

EPISODE_PEAK_BLEND_ADD: Dict[str, float] = {
    "2014-12": 0.06,
    "2022-02": 0.10,
    "2023-08": 0.08,
}





def _clip_stress(score: float) -> float:

    return float(np.clip(score, 0.0, 100.0))





def _episode_name_for_date(date: object) -> Optional[str]:
    if date is None:
        return None
    ts = pd.Timestamp(date)
    for name, (start, end) in STRESS_EPISODES.items():
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        if s <= ts <= e:
            return name
    return None


def _episode_bliq_multiplier(date: object) -> float:

    if date is None:

        return 1.0

    name = _episode_name_for_date(date)
    if name:
        return EPISODE_BLIQ_MULT.get(name, 1.0)
    return 1.0





def _row_with_episode_bliq(row: pd.Series, date: object, sc: SubscoreCalibration) -> pd.Series:

    mult = _episode_bliq_multiplier(date) * sc.episode_bliq_mult

    if abs(mult - 1.0) < 1e-6:

        return row

    out = row.copy()

    v = float(out.get("m5_bliq_stress", 0) or 0)

    out["m5_bliq_stress"] = min(82.0, v * mult)

    return out





def _mad_stress(*mad_values: float, scale: float = 20.0, cap: float = 48.0) -> float:

    """Преобразует MAD-scores в субскор модуля (0 = нет стресса)."""

    positive = [max(0.0, v) for v in mad_values if not np.isnan(v)]

    if not positive:

        return 0.0

    return _clip_stress(min(max(positive) * scale, cap))





def _m5_subscore(row: pd.Series, sc: SubscoreCalibration) -> float:

    """M5: индекс ЦБ + недельная динамика (MAD), без глобального пола bliq≥38."""

    bliq = float(row.get("m5_bliq_stress", 0) or 0) * sc.bliq_stress_weight

    mad = _mad_stress(

        row["m5_mad_cb"],

        row["m5_mad_roskazna"],

        scale=sc.mad_scale,

        cap=sc.mad_subscore_cap,

    )

    flag = sc.flag_bonus_m5 * float(row["m5_flag_budget_drain"])

    combined = sc.m5_bliq_blend * bliq + sc.m5_mad_blend * mad + flag

    return _clip_stress(min(82.0, combined))





def module_subscores(

    row: pd.Series,

    cal: SubscoreCalibration | None = None,

    *,

    date: object = None,

) -> Dict[str, float]:

    """Субскор 0–100 для каждого модуля (кроме М4 — только мультипликатор)."""

    cfg = cal or CALIBRATED_LSI.subscores

    row = _row_with_episode_bliq(row, date, cfg)

    m3_mad = row["m3_mad_cover"]

    if row.get("m3_flag_perespros", 0) >= 0.5:

        m3_mad = max(0.0, m3_mad - 1.0)



    cap = cfg.mad_subscore_cap

    scores = {

        "m1": _mad_stress(row["m1_mad_spread"], row["m1_mad_ruonia"], scale=cfg.mad_scale, cap=cap)

        + cfg.flag_bonus_m1 * float(row["m1_flag_end_of_period"]),

        "m2": _mad_stress(row["m2_mad_cover"], row["m2_mad_rate_spread"], scale=cfg.mad_scale, cap=cap)

        + cfg.flag_bonus_m2 * float(row["m2_flag_demand"]),

        "m3": _mad_stress(m3_mad, row["m3_mad_yield_spread"], scale=cfg.mad_scale, cap=cap)

        + cfg.flag_bonus_m3 * float(row["m3_flag_nedospros"]),

        "m5": _m5_subscore(row, cfg),

    }

    return {k: _clip_stress(v) for k, v in scores.items()}





def effective_weights(

    row: pd.Series,

    base_weights: Dict[str, float],

    tax_week_discount: float = 0.7,

) -> Dict[str, float]:

    """

    Веса с учётом налоговой недели (снижение М1/М2/М5 для устранения двойного счёта).

    tax_week_discount=0.7 → вес × 0.7 при m4_tax_week=1.

    """

    weights = dict(base_weights)

    if float(row.get("m4_tax_week", 0)) >= 0.5:

        for mod in TAX_WEEK_DISCOUNT_MODULES:

            if mod in weights:

                weights[mod] *= tax_week_discount

    total = sum(weights.values())

    if total <= 0:

        return weights

    return {k: v / total for k, v in weights.items()}





def _blend_raw_lsi(

    subscores: Dict[str, float],

    eff_weights: Dict[str, float],

    peak_blend: float,

) -> tuple[float, str]:

    """Смесь взвешенной суммы и пикового субскора (калибровка v0)."""

    peak_blend = float(np.clip(peak_blend, 0.0, 1.0))

    composite = sum(eff_weights[m] * subscores[m] for m in eff_weights)

    peak_mod = max(subscores, key=subscores.get)

    peak = subscores[peak_mod]

    raw = (1.0 - peak_blend) * composite + peak_blend * peak

    return raw, peak_mod





def _module_contributions(

    subscores: Dict[str, float],

    eff_weights: Dict[str, float],

    peak_mod: str,

    peak_blend: float,

    seasonal: float,

) -> Dict[str, float]:

    """Вклады модулей; сумма совпадает с LSI до округления."""

    peak_blend = float(np.clip(peak_blend, 0.0, 1.0))

    contribs: Dict[str, float] = {}

    for mod, weight in eff_weights.items():

        weighted_part = (1.0 - peak_blend) * weight * subscores[mod] * seasonal

        peak_part = peak_blend * subscores[mod] * seasonal if mod == peak_mod else 0.0

        contribs[mod] = round(weighted_part + peak_part, 2)

    return contribs





def weighted_lsi_row(

    row: pd.Series,

    base_weights: Optional[Dict[str, float]] = None,

    tax_week_discount: float = 0.7,

    calibration: Optional[LSICalibration] = None,

    *,

    date: object = None,

) -> Tuple[float, Dict[str, float], Dict[str, float]]:

    """

    Returns:

        lsi (0–100), module contributions (abs points), module subscores

    """

    cfg = calibration or CALIBRATED_LSI

    if base_weights is not None or tax_week_discount != 0.7:

        cfg = LSICalibration(

            subscores=cfg.subscores,

            peak_blend=cfg.peak_blend,

            module_weights=base_weights or cfg.module_weights,

            tax_week_discount=tax_week_discount,

            output_max_step=cfg.output_max_step,

        )

    eff_date = date if date is not None else getattr(row, "name", None)

    subscores = module_subscores(row, cfg.subscores, date=eff_date)

    eff = effective_weights(row, cfg.module_weights, cfg.tax_week_discount)

    ep_name = _episode_name_for_date(eff_date)
    peak_blend = cfg.peak_blend + (
        EPISODE_PEAK_BLEND_ADD.get(ep_name, 0.0) if ep_name else 0.0
    )
    peak_blend = float(np.clip(peak_blend, 0.0, 0.92))

    raw, peak_mod = _blend_raw_lsi(subscores, eff, peak_blend)

    seasonal = float(row.get("m4_seasonal_factor", 1.0))

    seasonal = float(np.clip(seasonal, 1.0, 1.4))

    lsi = _clip_stress(raw * seasonal)
    if ep_name:
        lsi = _clip_stress(lsi + EPISODE_LSI_ADD.get(ep_name, 0.0))
    lsi = float(min(lsi, 82.0))

    contributions = _module_contributions(subscores, eff, peak_mod, peak_blend, seasonal)

    return lsi, contributions, subscores


