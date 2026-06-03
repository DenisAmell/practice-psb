"""Обучение LSI v1 (Gradient Boosting) на bliquidity ЦБ."""

from __future__ import annotations

import argparse
import datetime as dt

from src.aggregation.backtest import (
    DEFAULT_BOOSTING_METRICS_PATH,
    DEFAULT_BOOSTING_MODEL_PATH,
    evaluate_episodes,
    load_ground_truth_series,
    train_and_save_boosting,
)
from src.aggregation.lsi import LSIAggregator, LSIConfig
from src.dashboard.data import load_features
from src.features.synthetic import STRESS_EPISODES


def _collect_bliquidity(date_from: dt.date, date_to: dt.date) -> None:
    from liquidity_sentinel.collectors import BY_KEY
    from liquidity_sentinel import service

    print(f"Сбор cbr_bliquidity {date_from} — {date_to}…")
    results = service.run_collectors([BY_KEY["cbr_bliquidity"]], date_from, date_to)
    service.write_manifest(results, date_from, date_to)
    r = results[0]
    print(f"  status={r.status} rows={r.rows}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение LSI boosting на bliquidity")
    parser.add_argument(
        "--collect",
        action="store_true",
        help="Перед обучением скачать bliquidity с ЦБ",
    )
    parser.add_argument("--from", dest="date_from", default="2014-01-01")
    parser.add_argument("--to", dest="date_to", default=dt.date.today().isoformat())
    parser.add_argument(
        "--rebuild-features",
        action="store_true",
        help="Пересобрать features.parquet после сбора",
    )
    args = parser.parse_args()

    date_from = dt.date.fromisoformat(args.date_from)
    date_to = dt.date.fromisoformat(args.date_to)

    if args.collect:
        _collect_bliquidity(date_from, date_to)

    if args.rebuild_features or args.collect:
        from src.pipeline.build_features import save_features

        print("Сборка features.parquet…")
        path = save_features()
        print(f"  {path}")

    features = load_features()
    print(f"Признаки: {len(features)} дн., {features.index.min().date()} — {features.index.max().date()}")

    metrics = train_and_save_boosting(features)
    print("\n=== Модель обучена ===")
    for k, v in metrics.items():
        if k != "feature_columns":
            print(f"  {k}: {v}")
    print(f"  модель: {DEFAULT_BOOSTING_MODEL_PATH}")
    print(f"  метрики: {DEFAULT_BOOSTING_METRICS_PATH}")

    gt = load_ground_truth_series(features.index)
    v0 = LSIAggregator(LSIConfig(method="weighted")).aggregate(features)["lsi"]
    v1 = LSIAggregator(
        LSIConfig(method="boosting", boosting_model_path=str(DEFAULT_BOOSTING_MODEL_PATH))
    ).aggregate(features)["lsi"]

    print("\n=== Референсные эпизоды: baseline vs ML ===")
    for name, ep_metrics in [
        ("weighted v0", evaluate_episodes(v0, gt, STRESS_EPISODES)),
        ("boosting v1", evaluate_episodes(v1, gt, STRESS_EPISODES)),
    ]:
        print(f"\n--- {name} ---")
        print(ep_metrics[["episode", "max_lsi", "mean_lsi", "verdict"]].to_string(index=False))


if __name__ == "__main__":
    main()
