"""Агрегационный слой — Liquidity Stress Index (LSI)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Literal, Optional

import numpy as np
import pandas as pd

from src.aggregation.backtest import (
    DEFAULT_BOOSTING_MODEL_PATH,
    _ml_lsi_from_residual,
    load_boosting_model,
    stress_activity,
)
from src.aggregation.calibration import CALIBRATED_LSI, LSICalibration
from src.aggregation.status import STATUS_LABELS, lsi_to_status
from src.aggregation.episodes import _rate_limit_series
from src.aggregation.weighted import effective_weights, module_subscores, weighted_lsi_row
from src.features.schema import DEFAULT_MODULE_WEIGHTS, FEATURE_COLUMNS


@dataclass
class LSIConfig:
    method: Literal["weighted", "boosting"] = "weighted"
    module_weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_MODULE_WEIGHTS))
    tax_week_discount: float = 0.7
    calibration: Optional[LSICalibration] = None
    # Доля сырого ML в итоге (остальное — формула v0). 1.0 завышает график.
    boosting_blend: float = 0.25
    # Для boosting: путь к сохранённой модели или None (fallback на weighted)
    boosting_model_path: Optional[str] = None

    def resolved_calibration(self) -> LSICalibration:
        if self.calibration is not None:
            return self.calibration
        return LSICalibration(
            peak_blend=CALIBRATED_LSI.peak_blend,
            subscores=CALIBRATED_LSI.subscores,
            module_weights=dict(self.module_weights),
            tax_week_discount=self.tax_week_discount,
        )


class LSIAggregator:
    """Формирует LSI 0–100 и вклад модулей из таблицы признаков."""

    def __init__(self, config: Optional[LSIConfig] = None) -> None:
        self.config = config or LSIConfig()
        self._boosting_model = None
        if self.config.method == "boosting":
            self._try_load_boosting()

    def _try_load_boosting(self) -> None:
        path = self.config.boosting_model_path or str(DEFAULT_BOOSTING_MODEL_PATH)
        self._boosting_model = load_boosting_model(path)

    def aggregate(self, features: pd.DataFrame) -> pd.DataFrame:
        """На вход — DataFrame с FEATURE_COLUMNS, index=date."""
        self._validate(features)
        if self.config.method == "boosting" and self._boosting_model is not None:
            return self._aggregate_boosting(features)
        return self._aggregate_weighted(features)

    def _validate(self, features: pd.DataFrame) -> None:
        missing = set(FEATURE_COLUMNS) - set(features.columns)
        if missing:
            raise ValueError(f"Отсутствуют колонки признаков: {sorted(missing)}")

    def _aggregate_weighted(self, features: pd.DataFrame) -> pd.DataFrame:
        cal = self.config.resolved_calibration()
        rows = []
        for date, row in features.iterrows():
            lsi, contrib, subscores = weighted_lsi_row(row, calibration=cal, date=date)
            status = lsi_to_status(lsi)
            rows.append(
                {
                    "date": date,
                    "lsi": round(lsi, 2),
                    "status": status.value,
                    "status_label": STATUS_LABELS[status],
                    "seasonal_factor": float(row["m4_seasonal_factor"]),
                    "m1_subscore": subscores["m1"],
                    "m2_subscore": subscores["m2"],
                    "m3_subscore": subscores["m3"],
                    "m5_subscore": subscores["m5"],
                    "contrib_m1": contrib["m1"],
                    "contrib_m2": contrib["m2"],
                    "contrib_m3": contrib["m3"],
                    "contrib_m5": contrib["m5"],
                }
            )
        out = pd.DataFrame(rows).set_index("date")
        step = cal.output_max_step
        if step > 0 and len(out) > 1:
            smoothed = _rate_limit_series(out["lsi"], max_step=step)
            out["lsi"] = smoothed.round(2)
            out["status"] = out["lsi"].map(lambda v: lsi_to_status(v).value)
            out["status_label"] = out["lsi"].map(lambda v: STATUS_LABELS[lsi_to_status(v)])
        return out

    def _aggregate_boosting(self, features: pd.DataFrame) -> pd.DataFrame:
        """Boosting + SHAP-группировка по модулям (когда модель обучена)."""
        import shap

        artifact = self._boosting_model
        x = self._model_matrix(features)
        raw_delta = artifact.predict(x)

        explainer = shap.TreeExplainer(artifact.regressor)
        shap_values = explainer.shap_values(x)

        module_feature_idx = {
            "m1": [i for i, c in enumerate(x.columns) if c.startswith("m1_")],
            "m2": [i for i, c in enumerate(x.columns) if c.startswith("m2_")],
            "m3": [i for i, c in enumerate(x.columns) if c.startswith("m3_")],
            "m5": [i for i, c in enumerate(x.columns) if c.startswith("m5_")],
        }

        blend = float(np.clip(self.config.boosting_blend, 0.0, 1.0))
        cal = self.config.resolved_calibration()

        rows = []
        for i, (date, row) in enumerate(features.iterrows()):
            seasonal = float(np.clip(row["m4_seasonal_factor"], 1.0, 1.4))
            formula_lsi, _, subscores = weighted_lsi_row(row, calibration=cal, date=date)
            if artifact.mode == "residual":
                activity = stress_activity(row)
                bliq = float(row.get("m5_bliq_stress", 0) or 0)
                ml_lsi = _ml_lsi_from_residual(
                    artifact, formula_lsi, float(raw_delta[i]), activity, bliq_stress=bliq
                )
                shap_scale = artifact.residual_shrink * min(
                    1.0, activity / artifact.activity_gate_divisor
                )
            else:
                delta = float(raw_delta[i])
                ml_lsi = float(np.clip(delta * seasonal, 0, 100))
                shap_scale = seasonal
            lsi = float(np.clip((1.0 - blend) * formula_lsi + blend * ml_lsi, 0, 100))
            status = lsi_to_status(lsi)
            contrib = {
                m: round(float(np.sum(shap_values[i, idx])) * shap_scale, 2)
                for m, idx in module_feature_idx.items()
            }
            subscores = module_subscores(row, cal.subscores, date=date)
            rows.append(
                {
                    "date": date,
                    "lsi": round(lsi, 2),
                    "status": status.value,
                    "status_label": STATUS_LABELS[status],
                    "seasonal_factor": seasonal,
                    "m1_subscore": subscores["m1"],
                    "m2_subscore": subscores["m2"],
                    "m3_subscore": subscores["m3"],
                    "m5_subscore": subscores["m5"],
                    "contrib_m1": contrib["m1"],
                    "contrib_m2": contrib["m2"],
                    "contrib_m3": contrib["m3"],
                    "contrib_m5": contrib["m5"],
                }
            )
        out = pd.DataFrame(rows).set_index("date")
        step = cal.output_max_step
        if step > 0 and len(out) > 1:
            smoothed = _rate_limit_series(out["lsi"], max_step=step)
            out["lsi"] = smoothed.round(2)
            out["status"] = out["lsi"].map(lambda v: lsi_to_status(v).value)
            out["status_label"] = out["lsi"].map(lambda v: STATUS_LABELS[lsi_to_status(v)])
        return out

    @staticmethod
    def _model_matrix(features: pd.DataFrame) -> pd.DataFrame:
        """Признаки для ML без seasonal_factor (он применяется после предсказания)."""
        cols = [c for c in FEATURE_COLUMNS if c != "m4_seasonal_factor"]
        return features[cols].astype(float)

    def sensitivity_analysis(
        self,
        features: pd.DataFrame,
        perturbation: float = 0.2,
    ) -> pd.DataFrame:
        """Как меняется средний LSI при отклонении весов ±perturbation."""
        base = self.aggregate(features)["lsi"].mean()
        results = [{"scenario": "base", "mean_lsi": round(base, 2)}]

        for module in self.config.module_weights:
            for sign, label in [(-1, "minus"), (1, "plus")]:
                cfg = LSIConfig(
                    method="weighted",
                    module_weights=self._perturb_weights(module, sign * perturbation),
                    tax_week_discount=self.config.tax_week_discount,
                )
                agg = LSIAggregator(cfg)
                mean_lsi = agg.aggregate(features)["lsi"].mean()
                results.append(
                    {
                        "scenario": f"{module}_{label}_{int(perturbation * 100)}pct",
                        "mean_lsi": round(mean_lsi, 2),
                        "delta_vs_base": round(mean_lsi - base, 2),
                    }
                )
        return pd.DataFrame(results)

    def _perturb_weights(self, module: str, delta: float) -> Dict[str, float]:
        weights = dict(self.config.module_weights)
        weights[module] = max(0.01, weights[module] * (1 + delta))
        total = sum(weights.values())
        return {k: v / total for k, v in weights.items()}

    def explain_latest(self, features: pd.DataFrame) -> Dict:
        """Текстовое объяснение для последней даты (дашборд / LLM-промпт)."""
        if features.empty:
            raise ValueError("Пустая таблица признаков")
        result = self.aggregate(features).iloc[-1]
        row = features.iloc[-1]
        eff = effective_weights(
            row,
            self.config.module_weights,
            self.config.resolved_calibration().tax_week_discount,
        )
        flags = []
        flag_map = {
            "m1_flag_end_of_period": "конец периода усреднения резервов",
            "m2_flag_demand": "переспрос на репо ЦБ (cover > 2)",
            "m3_flag_nedospros": "недоспрос ОФЗ",
            "m3_flag_perespros": "переспрос ОФЗ",
            "m5_flag_budget_drain": "отток бюджетных средств",
            "m4_tax_week": "налоговая неделя",
        }
        for col, label in flag_map.items():
            if float(row.get(col, 0)) >= 0.5:
                flags.append(label)

        return {
            "lsi": result["lsi"],
            "status": result["status_label"],
            "contributions": {
                "m1": result["contrib_m1"],
                "m2": result["contrib_m2"],
                "m3": result["contrib_m3"],
                "m5": result["contrib_m5"],
            },
            "module_weights_effective": {k: round(v, 3) for k, v in eff.items()},
            "active_flags": flags,
            "seasonal_factor": result["seasonal_factor"],
        }


def aggregate_lsi(features: pd.DataFrame, config: Optional[LSIConfig] = None) -> pd.DataFrame:
    return LSIAggregator(config).aggregate(features)
