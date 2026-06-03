# RU Liquidity Sentinel

Сбор данных (М1–М5), расчёт **Liquidity Stress Index (LSI)** и Streamlit-дашборд.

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

Сырые → `data/raw/`, CSV → `data/processed/`. В дашборде: **Коллекторы**.

## 3. Признаки

```powershell
python scripts/build_features.py
```

Итог: `data/processed/features.parquet`. В дашборде: **LSI → Пересобрать признаки**.

## 4. Дашборд

```powershell
streamlit run dashboard.py
```

| Раздел | Содержание |
|--------|------------|
| Коллекторы | сбор и статус источников |
| LSI | график, вклады, сигналы, стресс-эпизоды |

Метод LSI: **Baseline (формула)** или **ML** (нужна модель).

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
```

## LSI

Пороги: зелёный &lt; 40, жёлтый 40–70, красный ≥ 70.  
Подробнее: [docs/aggregation_rationale.md](docs/aggregation_rationale.md)

## Что не в git

`data/`, `*.pdf`, `*.pptx`, `.venv/` — см. [.gitignore](.gitignore)
