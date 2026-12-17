# Airbnb MLOps

Проект по дисциплине ML/DLOps.

**Задача:** оценить цену объявления Inside Airbnb London.

**Состав проекта:**

- `MLOPS_project.ipynb` - чтение данных из S3, разбиение, обучение и метрики
- `02_pipeline.ipynb` - тот же Pipeline, сохранение в `model.pkl` и прогноз (без повторного обучения)
- `03_mlflow.ipynb` - пять запусков Ridge с разным alpha и сравнение в MLflow
- `04_statistics.ipynb` - парный бутстрэп разницы MAE на сентябре
- `train.py` и `Dockerfile` - обучение в контейнере
- `app.py` и `Dockerfile.api` - сервис `POST /predict`
- `compose.yaml` - сервисы `train` и `api` с общим volume
- `streamlit_app.py` - сравнение прогнозов июня и сентября
- `samples/` - готовые CSV для Streamlit
- `tests/` - проверки данных, Pipeline и API без S3 и Docker
- `.github/workflows/tests.yml` - те же проверки в GitHub Actions
- `requirements.txt` - зависимости

1. Данные читаются из S3 (Yandex Object Storage):

- endpoint: `https://storage.yandexcloud.net`
- region: `ru-central1`
- bucket: `mlops26-course-bucket`
- key: `prepared/listings.csv`

В файле три снимка. Март 2026 (`2026-03-21`) - обучение, июнь (`2026-06-19`) - validation, сентябрь (`2026-09-17`) - тест. Модель учится только на марте, метрики считаются на сентябре.

Ключи доступа не хранятся в репозитории.
Перед запуском задайте переменные окружения `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`. Локально их можно положить в файл `.env` в корне проекта. Ноутбуки подхватывают этот файл, если он есть, и не перезаписывают уже заданные переменные.

2. Запуск ноутбука с обучением из корня проекта:

```bash
pip install -r requirements.txt
jupyter lab
```

Необходимо выполнить ноутбук `MLOPS_project.ipynb`.

3. Обучение и API из корня проекта:

```bash
docker compose up --build
```

Сервис `train` читает данные из S3, сохраняет `model.pkl` в том и завершается. Сервис `api` стартует после этого и слушает порт 8000.
Ключи по-прежнему берутся из переменных `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` (а если локально, то из файла `.env`).

Пример запроса:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"latitude":51.51,"longitude":-0.12,"accommodates":2,"bathrooms":1,"bedrooms":1,"beds":1,"minimum_nights":1,"neighbourhood_cleansed":"Westminster","property_type":"Entire rental unit","room_type":"Entire home/apt"}'
```

Ответ: `{"predicted_price": 286.87}`

4. MLflow из корня проекта:

Ноутбук `03_mlflow.ipynb` учит Pipeline через `train.py` и пишет запуски в локальный файл `mlflow.db`, эксперимент `airbnb-price`. Пять значений alpha: 0.01, 0.1, 1, 10 и 100. Для каждого сохраняются гиперпараметр, метрики июня и сентября и сам Pipeline. Июнь нужен, чтобы сравнить alpha, сентябрь - это тест. Сравнение в ноутбуке выводится через `mlflow.search_runs`. Отдельный сервер MLflow не нужен, `mlflow.db` в репозиторий не входит.

Меньшая ошибка на июне у alpha=100. В Docker и API остаётся alpha=1.

5. Тесты из корня проекта:

```bash
python -m pytest -q tests
```

Проверяется подготовка трёх снимков, преобразования Pipeline, совпадение прогнозов после сохранения и ответ `POST /predict`.

6. CI

Файл `.github/workflows/tests.yml` запускает те же тесты на push и pull request. В Actions ставится Python 3.12 и зависимости из `requirements.txt`. Секреты, Docker и полное обучение там не используются.

7. Streamlit из корня проекта:

```bash
python -m streamlit run streamlit_app.py
```

Приложение открывается на порту 8501. По умолчанию сравниваются `samples/june_predictions.csv` (июнь) и `samples/september_predictions.csv` (сентябрь): число объявлений, распределение цен и статистики. Свой CSV со столбцом `predicted_price` можно поставить вместо любого из этих файлов.

Форма одного объявления читает локальный `model.pkl` в корне проекта. Этого файла в репозитории нет. Если его нет рядом с приложением, сравнение выборок всё равно работает.

8. Дополнительное сравнение

В ноутбуке `04_statistics.ipynb` две модели Ridge учатся на марте и сравниваются на одних и тех же объявлениях сентября. alpha=1 - модель из API, alpha=100 - модель с меньшей ошибкой на июне. Тест - парный бутстрэп разницы MAE, 2000 выборок. 95% интервал разницы лежит выше нуля, одностороннее p < 0.0005: на сентябре alpha=100 точнее, и это не случайность состава теста.
