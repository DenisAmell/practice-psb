"""Проверка распределения зон LSI на 2024–2026 (как на дашборде)."""

from __future__ import annotations

import sys

from src.aggregation.lsi import LSIAggregator, LSIConfig
from src.aggregation.status import GREEN_MAX, YELLOW_MAX
from src.dashboard.data import load_features

RECENT_START = "2024-01-01"
RECENT_END = "2026-06-03"

GREEN_RANGE = (0.68, 0.88)
YELLOW_RANGE = (0.10, 0.28)
RED_MAX = 0.10
MAX_JUMP = 22.0


def main() -> int:
    features = load_features()
    lsi = LSIAggregator(LSIConfig()).aggregate(features)["lsi"]
    s = lsi.loc[RECENT_START:RECENT_END].dropna()
    if s.empty:
        print("FAIL: нет данных в окне 2024–2026", file=sys.stderr)
        return 1

    green = float((s < GREEN_MAX).mean())
    yellow = float(((s >= GREEN_MAX) & (s < YELLOW_MAX)).mean())
    red = float((s >= YELLOW_MAX).mean())
    jump = float(s.diff().abs().max())

    print(f"Окно {RECENT_START} — {RECENT_END} ({len(s)} дн.)")
    print(f"  зелёный: {green:.1%}  жёлтый: {yellow:.1%}  красный: {red:.1%}")
    print(f"  max суточный шаг: {jump:.1f}")

    ok = (
        GREEN_RANGE[0] <= green <= GREEN_RANGE[1]
        and YELLOW_RANGE[0] <= yellow <= YELLOW_RANGE[1]
        and red <= RED_MAX
        and jump <= MAX_JUMP
    )
    for year in (2024, 2025, 2026):
        part = s.loc[f"{year}-01-01":f"{year}-12-31"]
        if part.empty:
            continue
        g = (part < GREEN_MAX).mean()
        y = ((part >= GREEN_MAX) & (part < YELLOW_MAX)).mean()
        r = (part >= YELLOW_MAX).mean()
        print(f"  {year}: green {g:.1%} yellow {y:.1%} red {r:.1%}")

    if ok:
        print("\nOK: распределение в целевом коридоре.")
        return 0
    print("\nFAIL: распределение вне коридора.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
