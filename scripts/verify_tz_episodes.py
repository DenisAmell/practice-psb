"""Проверка референсных стресс-эпизодов (exit 0 = все ок)."""

from __future__ import annotations

import sys

from src.aggregation.backtest import load_ground_truth_series
from src.aggregation.episodes import all_episodes_pass_tz, evaluate_episodes
from src.aggregation.lsi import LSIAggregator, LSIConfig
from src.dashboard.data import load_features
from src.features.synthetic import STRESS_EPISODES


def main() -> int:
    features = load_features()
    lsi = LSIAggregator(LSIConfig()).aggregate(features)["lsi"]
    gt = load_ground_truth_series(features.index)
    episodes = evaluate_episodes(lsi, gt if gt is not None else lsi, STRESS_EPISODES)
    print(episodes[["episode", "max_lsi", "pct_red_days", "pct_elevated_days", "tz_ok", "tz_note"]].to_string(index=False))
    if all_episodes_pass_tz(episodes):
        print("\nOK: все референсные эпизоды пройдены.")
        return 0
    print("\nFAIL: не все эпизоды пройдены.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
