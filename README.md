# imdb-spark-project

Проект зосереджений на аналізі великих масивів даних із відкритих джерел, зокрема набору даних IMDB. Робота охоплює повний цикл обробки даних: від налаштування середовища та розробки схем до виконання аналітичних трансформацій та збереження результатів.

## Що всередині

- **Завантаження та схеми** — читання семи TSV-таблиць IMDb у Spark DataFrame з явними схемами, парсинг масивів (жанри, професії, режисери тощо).
- **Перевірка та очищення даних** — огляд схем і пропусків, видалення неінформативних ознак, загальна статистика датасету.
- **Бізнес-питання** — 36 аналітичних питань у 6 групах (див. [business.md](business.md)): filter, join, group by, window functions; результати зберігаються в CSV, частина — з графіками.
- **Машинне навчання** (`ml/`) — регресія `averageRating` та класифікація `is_high_rated` (`averageRating >= 7.0`) на моделях LinearRegression / LogisticRegression, DecisionTree, RandomForest з підбором гіперпараметрів через CrossValidator.

## Структура файлів

```
.
├── extract.py               # SparkSession + читання всіх таблиць з data/
├── schemas.py               # StructType-схеми для кожної таблиці
├── verify_data.py           # перегляд перших рядків і схем
├── data_cleaning.py         # аналіз пропусків, видалення неінформативних колонок
├── dataset_statistics.py    # загальна статистика датасету
├── operations.py            # базові трансформації (топ тайтли, жанри, актори, тривалість)
├── main.py                  # демонстрація базових трансформацій з operations.py
├── business_questions.py    # запуск усіх бізнес-питань (Q1–Q36)
├── *_questions.py           # бізнес-питання окремих учасників (по групах)
├── business.md              # перелік бізнес-питань
├── explain_analysis.md      # аналіз планів виконання (explain)
├── explain_plans.txt        # плани виконання, які пише business_questions.py
├── ml/
│   ├── feature_engineering.py    # модельний датасет, ознаки, train/test split
│   ├── regression_models.py      # регресійні моделі + сітки гіперпараметрів
│   ├── classification_models.py  # класифікатори + сітки гіперпараметрів
│   ├── model_evaluation.py       # метрики, CrossValidator, збереження метрик
│   ├── visualization.py          # графіки в results/ml_plots/
│   └── run_analysis.py           # точка входу ML-етапу
├── test.py                  # перевірка, що Spark запускається
├── Dockerfile
└── docker-compose.yml
```

## Дані

Завантажте таблиці з [IMDb Non-Commercial Datasets](https://datasets.imdbws.com/) і покладіть **у стисненому вигляді** (`.tsv.gz`) у папку `data/` у корені проєкту:

```
data/
├── name.basics.tsv.gz
├── title.akas.tsv.gz
├── title.basics.tsv.gz
├── title.crew.tsv.gz
├── title.episode.tsv.gz
├── title.principals.tsv.gz
└── title.ratings.tsv.gz
```

Папки `data/` та `results/` додані в `.gitignore` — не комітьте їх.

## Запуск локально

Потрібні Python 3.11+, Java 17 та пакети:

```bash
pip install pyspark==4.1.1 numpy pandas matplotlib seaborn
```

Усі команди запускаються з кореня проєкту:

```bash
# базові трансформації (вивід у консоль)
python main.py

# усі бізнес-питання -> results/*.csv, visualizations/*.png, explain_plans.txt
python business_questions.py

# ML-етап -> results/ml_metrics.csv, results/ml_plots/*.png
python -m ml.run_analysis
```

## Запуск у Docker

```bash
# базові трансформації (main.py)
docker compose run app

# ML-етап
docker compose run ml-analysis
```

`data/` і `results/` монтуються в контейнер як томи, тож дані беруться з локальної папки, а результати з'являються в локальній `results/`.
