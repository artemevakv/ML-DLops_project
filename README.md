# Airbnb MLOps

Проект по дисциплине ML/DLOps.

Задача: оценить цену объявления Inside Airbnb London.

Данные читаются из S3 (Yandex Object Storage):

- endpoint: `https://storage.yandexcloud.net`
- region: `ru-central1`
- bucket: `mlops26-course-bucket`
- key: `prepared/train.csv`

Ключи доступа не хранятся в репозитории. Перед запуском задайте переменные окружения `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`. Локально их можно положить в файл `.env` в корне проекта. Ноутбук подхватывает этот файл, если он есть, и не перезаписывает уже заданные переменные.

Запуск ноутбука с обучением из корня проекта:

```bash
pip install -r requirements.txt
jupyter lab
```

Откройте `MLOPS_project.ipynb` и выполните ячейки сверху вниз.
