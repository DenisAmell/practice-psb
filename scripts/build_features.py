"""Сборка features.parquet из CSV коллекторов."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.build_features import build_features, save_features


def main() -> None:
    path = save_features()
    df = build_features()
    print(f"Saved: {path}")
    print(f"Rows: {len(df)}, from {df.index.min().date()} to {df.index.max().date()}")
    print(df.tail(3).to_string())


if __name__ == "__main__":
    main()
