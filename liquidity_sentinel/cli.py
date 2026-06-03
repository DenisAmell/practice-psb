"""CLI сбора данных RU Liquidity Sentinel.

Примеры:
    python -m liquidity_sentinel.cli                 # собрать всё
    python -m liquidity_sentinel.cli --source cbr    # только источники ЦБ
    python -m liquidity_sentinel.cli --key minfin_ofz
    python -m liquidity_sentinel.cli --from 2022-01-01 --to 2022-12-31
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging

from . import config, service
from .collectors import ALL_COLLECTORS


def _parse_date(s: str) -> dt.date:
    return dt.datetime.strptime(s, "%Y-%m-%d").date()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="liquidity_sentinel.cli",
        description="Сбор данных из открытых источников (ЦБ РФ, Минфин, Росказна, Мосбиржа).",
    )
    p.add_argument("--source", choices=["all", "cbr", "minfin", "moex", "roskazna"],
                   default="all", help="группа источников")
    p.add_argument("--key", help="конкретный коллектор по ключу (см. список ниже)")
    p.add_argument("--from", dest="date_from", type=_parse_date,
                   default=config.DEFAULT_FROM, help="дата начала (YYYY-MM-DD)")
    p.add_argument("--to", dest="date_to", type=_parse_date,
                   default=config.DEFAULT_TO, help="дата конца (YYYY-MM-DD)")
    p.add_argument("--list", action="store_true", help="показать доступные коллекторы и выйти")
    p.add_argument("-v", "--verbose", action="store_true", help="подробный лог")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.list:
        print("Доступные коллекторы:")
        for c in ALL_COLLECTORS:
            print(f"  {c.key:18s} [{c.module}] {c.title}")
        return 0

    try:
        collectors = service.select_collectors(source=args.source, key=args.key)
    except ValueError as exc:
        raise SystemExit(str(exc))
    print(f"Период: {args.date_from} … {args.date_to} | коллекторов: {len(collectors)}\n")

    results = service.run_collectors(collectors, args.date_from, args.date_to)

    # Сводка.
    print("\n" + "=" * 72)
    print(f"{'КЛЮЧ':18s} {'МОД':4s} {'СТАТУС':7s} {'СТРОК':>7s}  ФАЙЛ")
    print("-" * 72)
    ok = 0
    for r in results:
        ok += r.status == "ok"
        fname = (r.processed_path or "").split("/")[-1]
        print(f"{r.key:18s} {r.module:4s} {r.status:7s} {r.rows:7d}  {fname}")
        if r.error:
            print(f"    └─ {r.error}")
    print("-" * 72)
    print(f"Успешно: {ok}/{len(results)}")

    # Манифест запуска.
    mpath = service.write_manifest(results, args.date_from, args.date_to)
    print(f"Манифест: {mpath}")

    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
