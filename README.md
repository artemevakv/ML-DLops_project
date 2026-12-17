# Airbnb MLOps

Проект по дисциплине ML/DLOps.

**Задача:** оценить цену объявления Inside Airbnb London.

**Состав проекта:**

- `MLOPS_project.ipynb` - чтение данных из S3, разбиение, обучение и метрики
- `02_pipeline.ipynb` - тот же Pipeline, сохранение в `model.pkl` и прогноз (без повторного обучения)
- `train.py` и `Dockerfile` - обучение в контейнере
- `app.py` и `Dockerfile.api` - сервис `POST /predict`
- `compose.yaml` - сервисы `train` и `api` с общим volume
- `requirements.txt` - зависимости

1. Данные читаются из S3 (Yandex Object Storage):

- endpoint: `https://storage.yandexcloud.net`
- region: `ru-central1`
- bucket: `mlops26-course-bucket`
- key: `prepared/listings.csv`

В файле три снимка. Март 2026 (`2026-03-21`) - обучение, июнь (`2026-06-19`) - validation, сентябрь (`2026-09-17`) - тест. Модель учится только на марте, метрики считаются на сентябре.

Правильные версии после замены данных лежат в ветках `feature/training-right`, `feature/pipeline-right`, `feature/docker-batch-right` и `feature/docker-api-right`.

Ключи доступа не хранятся в репозитории. 
Перед запуском задайте переменные окружения `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`. Локально их можно положить в файл `.env` в корне проекта. Ноутбук подхватывает этот файл, если он есть, и не перезаписывает уже заданные переменные.

2. Запуск ноутбука с обучением из корня проекта:

```bash
pip install -r requirements.txt
jupyter lab
```

Откройте `MLOPS_project.ipynb` и выполните ячейки сверху вниз.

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
