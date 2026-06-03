"""Демо агрегационного слоя LSI на синтетических признаках."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aggregation.lsi import LSIAggregator, LSIConfig
from src.aggregation.episodes import evaluate_episodes
from src.features.synthetic import STRESS_EPISODES, generate_synthetic_features


def main() -> None:
    features = generate_synthetic_features()
    config = LSIConfig(method="weighted")
    aggregator = LSIAggregator(config)
    result = aggregator.aggregate(features)

    print("=== RU Liquidity Sentinel — LSI demo ===\n")
    print("Последние 5 дней:")
    print(result[["lsi", "status_label", "contrib_m1", "contrib_m2", "contrib_m3", "contrib_m5"]].tail())

    print("\n--- Объяснение последней даты ---")
    explanation = aggregator.explain_latest(features)
    print(f"LSI: {explanation['lsi']} ({explanation['status']})")
    print(f"Вклад модулей: {explanation['contributions']}")
    print(f"Активные флаги: {explanation['active_flags'] or 'нет'}")

    print("\n--- Стресс-эпизоды (средний LSI) ---")
    # Псевдо ground truth для демо: масштабированный L2
    pseudo_gt = (result["lsi"] * 0.9 + 5).rename("ground_truth")
    episodes_df = evaluate_episodes(result["lsi"], pseudo_gt, STRESS_EPISODES)
    print(episodes_df.to_string(index=False))

    print("\n--- Sensitivity analysis (веса ±20%) ---")
    sens = aggregator.sensitivity_analysis(features, perturbation=0.2)
    print(sens.to_string(index=False))


if __name__ == "__main__":
    main()
