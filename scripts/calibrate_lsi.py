"""Подбор peak_blend и бонусов флагов по референсным эпизодам."""

from __future__ import annotations

import argparse
from itertools import product

import pandas as pd

from src.aggregation.calibration import LSICalibration, SubscoreCalibration
from src.aggregation.episodes import evaluate_episodes
from src.aggregation.lsi import LSIAggregator, LSIConfig
from src.aggregation.status import GREEN_MAX, YELLOW_MAX
from src.dashboard.data import load_features
from src.features.synthetic import STRESS_EPISODES


def _episode_score(lsi: pd.Series) -> dict:
    gt = lsi * 0.9 + 5
    ep = evaluate_episodes(lsi, gt, STRESS_EPISODES)
    mins = {row["episode"]: float(row["max_lsi"]) for _, row in ep.iterrows()}
    return {
        "min_max": min(mins.values()) if mins else 0.0,
        "episodes": mins,
        "table": ep,
    }


def _median_recent(lsi: pd.Series) -> float:
    return float(lsi.loc["2025-01-01":].median())


def grid_search(features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for peak_blend, m2_bonus, m5_bonus in product(
        [0.30, 0.35, 0.40, 0.45, 0.50],
        [15.0, 18.0, 21.0],
        [20.0, 22.0, 25.0],
    ):
        cal = LSICalibration(
            peak_blend=peak_blend,
            subscores=SubscoreCalibration(
                flag_bonus_m2=m2_bonus,
                flag_bonus_m5=m5_bonus,
            ),
        )
        lsi = LSIAggregator(LSIConfig(calibration=cal)).aggregate(features)["lsi"]
        score = _episode_score(lsi)
        rows.append(
            {
                "peak_blend": peak_blend,
                "flag_m2": m2_bonus,
                "flag_m5": m5_bonus,
                "min_episode_max": score["min_max"],
                "2014_max": score["episodes"].get("2014-12", 0),
                "2022_max": score["episodes"].get("2022-02", 0),
                "2023_max": score["episodes"].get("2023-08", 0),
                "median_2025plus": _median_recent(lsi),
            }
        )
    df = pd.DataFrame(rows)
    ok = df[
        (df["2014_max"] >= YELLOW_MAX)  # 2014-12: красная зона (≥ 70)
        & (df["2022_max"] >= YELLOW_MAX)  # 2022-02: красная зона
        & (df["2023_max"] >= GREEN_MAX)  # 2023-08: жёлтая зона (≥ 40)
        & (df["median_2025plus"] < GREEN_MAX)
    ]
    return ok.sort_values(["min_episode_max", "median_2025plus"], ascending=[False, True])


def main() -> None:
    parser = argparse.ArgumentParser(description="Калибровка baseline LSI по референсным эпизодам")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Разрешить синтетику, если нет CSV/parquet",
    )
    args = parser.parse_args()

    features = load_features(allow_synthetic=args.demo)
    lsi = LSIAggregator().aggregate(features)["lsi"]
    print("=== Текущая калибровка (CALIBRATED_LSI) ===")
    print(_episode_score(lsi)["table"].to_string(index=False))
    print(f"Медиана LSI с 2025: {_median_recent(lsi):.1f}")

    print("\n=== Grid search (лучшие комбинации) ===")
    best = grid_search(features)
    if best.empty:
        print("Нет комбинаций, проходящих все ограничения.")
    else:
        print(best.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
