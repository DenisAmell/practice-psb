# RU Liquidity Sentinel

Дашборд и пайплайн **Liquidity Stress Index (LSI)** по данным ЦБ, Мосбиржи и казначейства.

Команды — из **корня репозитория** (где лежит `dashboard.py`). В PowerShell: `$env:PYTHONPATH = (Get-Location).Path`. В bash: `export PYTHONPATH="$PWD"`.

## 1. Окружение

```powershell
pip install -r requirements.txt
```

Нужны **pyarrow** (parquet) и для режима ML — **shap** (подтянется с обучением).

## 2. Данные (парсинг)

```powershell
python -m liquidity_sentinel.cli --from 2014-01-01
```

Сырые файлы → `data/raw/`, обработанные → `data/processed/`.  
В дашборде: раздел **Коллекторы** — статус источников и ручное обновление.

## 3. Признаки (модули М1–М5)

```powershell
python scripts/build_features.py
```

Итог: `data/processed/features.parquet` — без него LSI не откроется.  
В дашборде: **LSI → «Пересобрать признаки»** (то же самое).

## 4. Дашборд

```powershell
streamlit run dashboard.py
```

Откроется http://localhost:8501

| Вкладка | Назначение |
|---------|------------|
| **Коллекторы** | сырые данные, сбор |
| **LSI → Обзор** | график, статус, вклады модулей |
| **LSI → Сигналы** | MAD и флаги по модулям |
| **LSI → Стресс-эпизоды** | backtest на 2014-12 / 2022-02 / 2023-08 |

**Метод LSI** (сайдбар): **Baseline (формула)** или **ML** (нужна модель, см. п. 5).

## 5. ML (опционально)

```powershell
python scripts/train_lsi_boosting.py
```

Модель: `data/models/lsi_boosting.joblib`. Без файла в UI остаётся только baseline.

## 6. Проверки (CLI)

```powershell
python scripts/verify_tz_episodes.py    # референсные эпизоды
python scripts/verify_lsi_realism.py    # распределение зон 2024–2026
```

Калибровка параметров (разработка): `scripts/calibrate_lsi.py`, `scripts/calibrate_lsi_recent.py`.

## LSI

Пороги: зелёный &lt; 40, жёлтый 40–70, красный ≥ 70.

Подробнее по формуле и ML: [docs/aggregation_rationale.md](docs/aggregation_rationale.md)

## Что не попадает в git

- `*.pdf`, `*.pptx` и прочие офисные файлы (материалы задания — только локально)
- `data/raw/`, `data/processed/`, `data/models/` — артефакты сбора и обучения
- `.venv/`, `practice-psb/` (старый дубликат проекта)
- См. [.gitignore](.gitignore)

## Структура (кратко)

```
dashboard.py              → Streamlit
src/modules/              → М1–М5, признаки
src/aggregation/          → LSI, backtest, эпизоды
src/dashboard/            → страницы UI
liquidity_sentinel/       → CLI сбора данных
data/processed/           → parquet после сборки
```
