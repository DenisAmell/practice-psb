# RU Liquidity Sentinel

Сбор данных (М1–М5), расчёт **Liquidity Stress Index (LSI)** и единый Streamlit-дашборд.

Команды — из **корня репозитория** (где `dashboard.py`). В PowerShell: `$env:PYTHONPATH = (Get-Location).Path`. В bash: `export PYTHONPATH="$PWD"`.

## 1. Окружение

```powershell
pip install -r requirements.txt
```

Нужны **pyarrow** (parquet) и для режима ML — **shap**.

## 2. Данные (парсинг)

```powershell
python -m liquidity_sentinel.cli --from 2014-01-01
```

Сырые → `data/raw/`, CSV → `data/processed/`. В дашборде: **💧 Сбор данных**.

| Коллектор | Модуль | Выходной CSV |
|-----------|--------|--------------|
| cbr_reserves | M1 | m1_cbr_reserves.csv |
| cbr_ruonia | M1 | m1_cbr_ruonia.csv |
| cbr_keyrate | M2 | m2_cbr_keyrate.csv |
| cbr_repo | M2 | m2_cbr_repo.csv |
| minfin_ofz | M3 | m3_minfin_ofz.csv |
| moex_rgbi | M3 | m3_moex_indices.csv |
| fns_calendar | M4 | m4_fns_calendar.csv |
| roskazna_eks | M5 | m5_roskazna_eks.csv |
| cbr_bliquidity | M5 / GT | m5_cbr_bliquidity.csv |
| cbr_sors | M5 | m5_cbr_sors_files.csv |

## 3. Признаки (модули М1–М5)

```powershell
python scripts/build_features.py
```

Итог: `data/processed/features.parquet` — без него LSI не откроется.  
В дашборде: **LSI → «Пересобрать признаки»**.

## 4. Дашборд

```powershell
streamlit run dashboard.py
```

http://localhost:8501

| Раздел | Содержание |
|--------|------------|
| **📊 LSI (итог)** | график LSI, статус, вклады, сигналы, стресс-эпизоды |
| **💧 Сбор данных** | онлайн/офлайн коллекторы, графики M1–M5 |

Метод LSI: **Baseline (формула)** или **ML** (нужна `data/models/lsi_boosting.joblib`).

## 5. ML (опционально)

```powershell
python scripts/train_lsi_boosting.py
```

## 6. Проверки

```powershell
python scripts/verify_tz_episodes.py
python scripts/verify_lsi_realism.py
```

## Docker

```bash
docker compose up --build
docker compose run --rm collector --from 2014-01-01
```

## LSI

Пороги: зелёный &lt; 40, жёлтый 40–70, красный ≥ 70.  
Подробнее: [docs/aggregation_rationale.md](docs/aggregation_rationale.md)

## Что не в git

`data/`, `*.pdf`, `*.pptx`, `.venv/` — [.gitignore](.gitignore)

## Структура

```
dashboard.py           → единая точка входа
liquidity_sentinel/    → коллекторы, CLI
src/modules/           → признаки M1–M5
src/aggregation/       → LSI, backtest
src/dashboard/         → UI (LSI + сбор)
```
