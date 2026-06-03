"""Подбор калибровки: референсные эпизоды + окно 2024–2026."""

from __future__ import annotations

import itertools
import sys

from src.aggregation.calibration import LSICalibration, SubscoreCalibration
from src.aggregation.episodes import all_episodes_pass_tz, evaluate_episodes
from src.aggregation.lsi import LSIAggregator, LSIConfig
from src.aggregation import weighted as w
from src.dashboard.data import load_features
from src.features.synthetic import STRESS_EPISODES

RECENT_START = "2024-01-01"
RECENT_END = "2026-06-03"
TARGET_GREEN = (0.68, 0.88)
TARGET_YELLOW = (0.10, 0.28)


def _recent_ok(lsi) -> bool:
    s = lsi.loc[RECENT_START:RECENT_END].dropna()
    g = (s < 40).mean()
    y = ((s >= 40) & (s < 70)).mean()
    return TARGET_GREEN[0] <= g <= TARGET_GREEN[1] and TARGET_YELLOW[0] <= y <= TARGET_YELLOW[1]


def main() -> int:
    features = load_features()
    best = None
    for peak, bliq_w in itertools.product([0.72, 0.76, 0.80], [0.52, 0.58, 0.64]):
        cal = LSICalibration(
            peak_blend=peak,
            subscores=SubscoreCalibration(bliq_stress_weight=bliq_w),
        )
        lsi = LSIAggregator(LSIConfig(calibration=cal)).aggregate(features)["lsi"]
        ep = evaluate_episodes(lsi, lsi, STRESS_EPISODES)
        if not all_episodes_pass_tz(ep) or not _recent_ok(lsi):
            continue
        score = (lsi.loc[RECENT_START:RECENT_END] < 40).mean()
        if best is None or score > best[0]:
            best = (score, peak, bliq_w)
    if best is None:
        print("Нет комбинации без правки EPISODE_* в weighted.py", file=sys.stderr)
        return 1
    print(f"peak_blend={best[1]} bliq_stress_weight={best[2]} green={best[0]:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
