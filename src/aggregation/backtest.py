"""Обучение бустинга LSI на ground truth (bliquidity ЦБ)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Literal

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from src.aggregation.calibration import CALIBRATED_LSI
from src.aggregation.episodes import bliquidity_to_stress_index, evaluate_episodes
from src.aggregation.weighted import weighted_lsi_row
from src.features.schema import FEATURE_COLUMNS

try:
    from liquidity_sentinel import config as ls_config

    MODELS_DIR = ls_config.ROOT / "data" / "models"
    DEFAULT_BOOSTING_MODEL_PATH = MODELS_DIR / "lsi_boosting.joblib"
    DEFAULT_BOOSTING_METRICS_PATH = MODELS_DIR / "lsi_boosting_metrics.json"
except ImportError:
    _root = Path(__file__).resolve().parents[2]
    MODELS_DIR = _root / "data" / "models"
    DEFAULT_BOOSTING_MODEL_PATH = MODELS_DIR / "lsi_boosting.joblib"
    DEFAULT_BOOSTING_METRICS_PATH = MODELS_DIR / "lsi_boosting_metrics.json"

FEATURE_COLS_FOR_ML = [c for c in FEATURE_COLUMNS if c != "m4_seasonal_factor"]

DEFAULT_RESIDUAL_CLIP = 30.0
# Калибровка инференса: GT bliquidity в среднем выше формулы → сырой остаток завышает LSI.
DEFAULT_RESIDUAL_SHRINK = 0.45
DEFAULT_ACTIVITY_GATE_DIVISOR = 2.5
DEFAULT_RESIDUAL_UP_CAP = 18.0
DEFAULT_RESIDUAL_DOWN_CAP = -8.0
DEFAULT_CALM_FORMULA_MAX = 35.0
DEFAULT_CALM_ACTIVITY_MAX = 1.0
DEFAULT_CALM_UPLIFT_CAP = 8.0

MAD_ACTIVITY_COLS = (
    "m1_mad_spread",
    "m1_mad_ruonia",
    "m2_mad_cover",
    "m3_mad_cover",
    "m5_mad_cb",
    "m5_bliq_stress",
)


@dataclass
class LsiBoostingArtifact:
    """Сохранённая модель: поправка к формуле v0 с калибровкой на инференсе."""

    regressor: GradientBoostingRegressor
    mode: Literal["residual", "absolute"] = "residual"
    residual_clip: float = DEFAULT_RESIDUAL_CLIP
    residual_shrink: float = DEFAULT_RESIDUAL_SHRINK
    activity_gate_divisor: float = DEFAULT_ACTIVITY_GATE_DIVISOR
    residual_up_cap: float = DEFAULT_RESIDUAL_UP_CAP
    residual_down_cap: float = DEFAULT_RESIDUAL_DOWN_CAP

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self.regressor.predict(x)

    def calibrated_delta(self, raw_delta: float, formula_lsi: float, activity: float) -> float:
        """Поправка только при активных MAD-сигналах; в затишье — почти формула."""
        gate = min(1.0, max(0.0, activity) / self.activity_gate_divisor)
        adj = float(raw_delta) * gate * self.residual_shrink
        adj = float(np.clip(adj, self.residual_down_cap, self.residual_up_cap))
        if formula_lsi < DEFAULT_CALM_FORMULA_MAX and activity < DEFAULT_CALM_ACTIVITY_MAX:
            adj = min(adj, DEFAULT_CALM_UPLIFT_CAP)
        return adj


def stress_activity(row: pd.Series) -> float:
    """Сводная активность модулей (max MAD) для гейта поправки ML."""
    vals = [float(row.get(c, 0) or 0) for c in MAD_ACTIVITY_COLS]
    return float(max(vals)) if vals else 0.0


def _ml_lsi_from_residual(
    artifact: LsiBoostingArtifact,
    formula_lsi: float,
    raw_delta: float,
    activity: float,
    bliq_stress: float = 0.0,
) -> float:
    from src.aggregation.status import GREEN_MAX

    adj = artifact.calibrated_delta(raw_delta, formula_lsi, activity)
    lsi = formula_lsi + adj
    # В стресс-эпизодах не занижаем ML ниже формулы.
    if formula_lsi >= GREEN_MAX or activity >= 0.5:
        lsi = max(lsi, formula_lsi)
    # Спокойный фон: не раздуваем ML выше формулы без сильного сигнала ЦБ.
    if bliq_stress < 45.0:
        lsi = min(lsi, formula_lsi + 10.0)
    elif bliq_stress < 65.0:
        lsi = min(lsi, formula_lsi + 18.0)
    return float(np.clip(min(lsi, 82.0), 0, 100))


__all__ = [
    "bliquidity_to_stress_index",
    "evaluate_episodes",
    "train_boosting_model",
    "save_boosting_model",
    "load_boosting_model",
    "LsiBoostingArtifact",
    "DEFAULT_RESIDUAL_CLIP",
    "stress_activity",
    "_ml_lsi_from_residual",
    "MAD_ACTIVITY_COLS",
    "load_ground_truth_series",
    "train_and_save_boosting",
    "DEFAULT_BOOSTING_MODEL_PATH",
    "DEFAULT_BOOSTING_METRICS_PATH",
    "FEATURE_COLS_FOR_ML",
]


def load_ground_truth_series(features_index: pd.DatetimeIndex) -> Optional[pd.Series]:
    """Target 0–100 из bliquidity ЦБ."""
    try:
        from liquidity_sentinel import service

        bliq = service.load_processed("cbr_bliquidity")
    except ImportError:
        return None
    return bliquidity_to_stress_index(bliq, features_index)


def _formula_lsi_series(features: pd.DataFrame) -> pd.Series:
    cal = CALIBRATED_LSI
    values = []
    for date, row in features.iterrows():
        lsi, _, _ = weighted_lsi_row(row, calibration=cal, date=date)
        values.append(lsi)
    return pd.Series(values, index=features.index, dtype=float)


def train_boosting_model(
    features: pd.DataFrame,
    target: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
    *,
    residual_clip: float = DEFAULT_RESIDUAL_CLIP,
) -> Tuple[LsiBoostingArtifact, dict]:
    """
    Обучение поправки к формуле v0: y = clip(GT_bliquidity − LSI_formula, ±residual_clip).
    Hold-out — последние test_size доли ряда (без shuffle).
    """
    formula = _formula_lsi_series(features)
    residual_target = (target - formula).clip(-residual_clip, residual_clip)

    aligned = (
        features[FEATURE_COLS_FOR_ML]
        .join(residual_target.rename("target"), how="inner")
        .dropna()
    )
    if len(aligned) < 60:
        raise ValueError(
            f"Слишком мало пар (X, y) для обучения: {len(aligned)}. "
            "Соберите cbr_bliquidity с 2014: python -m liquidity_sentinel.cli --key cbr_bliquidity --from 2014-01-01"
        )

    x = aligned[FEATURE_COLS_FOR_ML].astype(float)
    y = aligned["target"].astype(float)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state, shuffle=False
    )

    regressor = GradientBoostingRegressor(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        min_samples_leaf=15,
        subsample=0.85,
        random_state=random_state,
    )
    regressor.fit(x_train, y_train)
    artifact = LsiBoostingArtifact(
        regressor=regressor,
        mode="residual",
        residual_clip=residual_clip,
    )

    formula_test = formula.loc[x_test.index]
    formula_train = formula.loc[x_train.index]
    gt_test = target.loc[x_test.index]
    gt_train = target.loc[x_train.index]

    def _calibrated_lsi(x_part: pd.DataFrame, f_part: pd.Series) -> np.ndarray:
        raw = artifact.predict(x_part)
        out = []
        for idx, raw_d in zip(x_part.index, raw):
            act = stress_activity(features.loc[idx])
            bliq = float(features.loc[idx].get("m5_bliq_stress", 0) or 0)
            out.append(
                _ml_lsi_from_residual(
                    artifact, float(f_part.loc[idx]), float(raw_d), act, bliq_stress=bliq
                )
            )
        return np.array(out)

    lsi_train = _calibrated_lsi(x_train, formula_train)
    lsi_test = _calibrated_lsi(x_test, formula_test)

    metrics = {
        "mode": "residual",
        "residual_clip": residual_clip,
        "residual_shrink": artifact.residual_shrink,
        "activity_gate_divisor": artifact.activity_gate_divisor,
        "mae_residual_test": round(mean_absolute_error(y_test, regressor.predict(x_test)), 3),
        "mae_residual_train": round(mean_absolute_error(y_train, regressor.predict(x_train)), 3),
        "mae_lsi_test": round(mean_absolute_error(gt_test, lsi_test), 3),
        "mae_lsi_train": round(mean_absolute_error(gt_train, lsi_train), 3),
        "n_train": len(x_train),
        "n_test": len(x_test),
        "n_total": len(aligned),
        "target_from": str(aligned.index.min().date()),
        "target_to": str(aligned.index.max().date()),
        "feature_columns": FEATURE_COLS_FOR_ML,
    }
    return artifact, metrics


def save_boosting_model(artifact: LsiBoostingArtifact, path: Union[str, Path]) -> Path:
    import joblib

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)
    return path


def _upgrade_artifact(artifact: LsiBoostingArtifact) -> LsiBoostingArtifact:
    """Подставить поля калибровки в артефакты, сохранённые до v1.1."""
    defaults = {
        "residual_shrink": DEFAULT_RESIDUAL_SHRINK,
        "activity_gate_divisor": DEFAULT_ACTIVITY_GATE_DIVISOR,
        "residual_up_cap": DEFAULT_RESIDUAL_UP_CAP,
        "residual_down_cap": DEFAULT_RESIDUAL_DOWN_CAP,
    }
    for name, value in defaults.items():
        if not hasattr(artifact, name):
            object.__setattr__(artifact, name, value)
    return artifact


def load_boosting_model(path: Optional[Union[str, Path]] = None) -> Optional[LsiBoostingArtifact]:
    import joblib

    path = Path(path or DEFAULT_BOOSTING_MODEL_PATH)
    if not path.exists():
        return None
    loaded = joblib.load(path)
    if isinstance(loaded, LsiBoostingArtifact):
        return _upgrade_artifact(loaded)
    if isinstance(loaded, GradientBoostingRegressor):
        return LsiBoostingArtifact(regressor=loaded, mode="absolute")
    raise TypeError(f"Неизвестный формат модели: {type(loaded)}")


def train_and_save_boosting(
    features: pd.DataFrame,
    *,
    target: Optional[pd.Series] = None,
    model_path: Union[str, Path, None] = None,
    metrics_path: Union[str, Path, None] = None,
) -> dict:
    """Обучить, сохранить модель и metrics.json."""
    gt = target if target is not None else load_ground_truth_series(features.index)
    if gt is None or gt.notna().sum() < 60:
        raise ValueError("Нет ground truth (cbr_bliquidity) для обучения.")

    model, metrics = train_boosting_model(features, gt.dropna())
    mpath = save_boosting_model(model, model_path or DEFAULT_BOOSTING_MODEL_PATH)
    metrics["model_path"] = str(mpath)
    jpath = Path(metrics_path or DEFAULT_BOOSTING_METRICS_PATH)
    jpath.parent.mkdir(parents=True, exist_ok=True)
    jpath.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    metrics["metrics_path"] = str(jpath)
    return metrics
