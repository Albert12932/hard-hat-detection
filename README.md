# Детекция работников без защитных касок

Курсовой проект, уровень 3. Готовая YOLOv8n дообучается на двух классах: `head` (голова без каски) и `helmet` (каска). Предсказание `head` даёт рамку головы. Класс `person` при подготовке игнорируется.

## Запуск с готовой моделью

Скачай архив `trained-model.tar.gz` из [релиза v1.0.0](https://github.com/Albert12932/hard-hat-detection/releases/tag/v1.0.0) и распакуй его в корень репозитория.

```sh
tar -xzf trained-model.tar.gz
docker compose up -d --build api
```

Открой [Swagger](http://localhost:8000/docs) и отправь фото через `POST /preview`. В архиве есть итоговые веса, метрики и журнал MLflow запуска `c7f3dbc15fcd4031bc7617295e25eaa2`. На тесте AP@0.50:0.95 по классу `head` составил **61,4%**, а полнота — **82,2%** при пороге, выбранном процедурой оценки.

## Воспроизведение обучения

Нужны Docker и Docker Compose. Команды выполняются из каталога проекта.

```sh
mkdir -p data runs
curl -fL 'https://www.kaggle.com/api/v1/datasets/download/andrewmvd/hard-hat-detection' -o data/hard-hat.zip
docker compose build train
docker compose run --rm train python project.py prepare
docker compose run --rm train
docker compose up -d api
```

Если загрузка через curl недоступна, скачай архив со страницы [Kaggle](https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection) и сохрани как `data/hard-hat.zip`. Подготовка переводит VOC XML в YOLO, удаляет точные дубликаты по декодированным пикселям и сохраняет разбиение 80/10/10 с seed 42 в `data/yolo/split.json`.

Если `data/yolo/dataset.yaml` уже есть, пропусти команду `prepare`.

По умолчанию обучение идёт 20 эпох на CPU при размере входа 640 и batch 8. Проверочный запуск удобно делать на отдельной выборке и с отдельным каталогом весов:

```sh
docker compose run --rm -e PROJECT_DATA=/app/data/smoke train python project.py prepare --archive /app/data/hard-hat.zip --limit 120
docker compose run --rm -e PROJECT_DATA=/app/data/smoke -e PROJECT_RUNS=/app/runs/smoke train python project.py train --epochs 1 --imgsz 160 --batch 4 --name smoke
docker compose run --rm -p 8001:8000 -e PROJECT_RUNS=/app/runs/smoke api
```

API проверочного запуска доступен на порту 8001.

## API

```sh
curl -fsS http://localhost:8000/health
curl -fsS -F 'file=@photo.jpg' http://localhost:8000/predict
```

В `/health` отображается идентификатор запуска MLflow. В `/predict` загрузи JPEG или PNG через поле `file`. Ответ содержит массив `detections`. У каждой детекции есть `class`, `confidence` и `box` с координатами `[x1, y1, x2, y2]` в пикселях. Порог уверенности API равен 0,25. Некорректный файл возвращает HTTP 400, файл больше 10 МБ — HTTP 413, отсутствие поля — HTTP 422. Проверить ответы в браузере можно на [странице API](http://localhost:8000/docs).

Чтобы увидеть рамки на своём фото, открой в Swagger `POST /preview`, нажми **Try it out**, выбери файл и нажми **Execute**. Сервис вернёт PNG с рамками, классами и оценками уверенности.

## Эксперименты и веса

Модель выбирается по AP@[0.50:0.95] класса `head` на валидации. После выбора скрипт оценивает её на тестовой выборке и записывает AP, полноту и общие метрики. Графики и примеры на размеченных батчах сохраняются в `runs/<run_id>/train` и `runs/<run_id>/test`.

MLflow по умолчанию пишет журнал в `runs/mlruns`. Чтобы открыть локальный интерфейс трекера, выполни:

```sh
docker compose run --rm -p 127.0.0.1:5000:5000 -e MLFLOW_ALLOW_FILE_STORE=true train sh -c 'pip install mlflow==3.6.0 && mlflow ui --backend-store-uri file:///app/runs/mlruns --host 0.0.0.0'
```

Открой [MLflow](http://127.0.0.1:5000), выбери эксперимент `hard-hat-detection` и запуск с идентификатором из `/health`. В запуске сохранены параметры, состав выборок, метрики по эпохам и файл модели.

Готовые веса находятся в `runs/<run_id>/model.pt`. Для запуска сервиса с готовыми весами перенеси этот файл и соответствующий `summary.json` из той же папки. Сохрани файл модели по указанному в `weights` пути относительно `runs/`, а `summary.json` скопируй как `runs/latest.json`. Затем выполни `docker compose up -d --build api`.

## Структура проекта

- `project.py` — команды подготовки данных и обучения.
- `hardhat/config.py` — пути, классы и seed.
- `hardhat/data.py` — преобразование разметки и разбиение данных.
- `hardhat/training.py` — обучение, проверка модели и запись эксперимента в MLflow.
- `hardhat/api.py` — загрузка весов и HTTP API.

Архитектура, предобученные веса и цикл обучения взяты из [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/).
