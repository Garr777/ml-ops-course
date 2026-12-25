# Будет расти по ходу курса. Правило: команду, которую приходится
# вспоминать по истории терминала, оформляем целью здесь.
.PHONY: help install check data prepare train eval test lint pipeline mlflow experiments threshold leaderboard promote serve docker-build docker-run up up-lite down drift retrain

PY := python

help:            ## Показать список команд
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS=":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install:         ## Установить зависимости
	$(PY) -m pip install -U pip
	$(PY) -m pip install -r requirements.txt -r requirements-dev.txt

check:           ## Проверить окружение
	$(PY) -m src.smoke_check

data:            ## Сгенерировать сырой датасет
	$(PY) -m src.data.generate

prepare:         ## Подготовить train/val/test
	$(PY) -m src.data.prepare

train:           ## Обучить модель
	$(PY) -m src.train

eval:            ## Проверить модель на тесте и применить порог качества
	$(PY) -m src.evaluate

test:            ## Прогнать тесты
	pytest

lint:            ## Проверить стиль
	ruff check src tests scripts

pipeline:        ## Воспроизвести пайплайн
	dvc repro

mlflow:          ## Поднять локальный MLflow на порту 5001
	mlflow server --host 127.0.0.1 --port 5001 --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts

experiments:     ## Прогнать сетку экспериментов в MLflow
	$(PY) -m scripts.run_experiments

threshold:       ## Подобрать порог классификации по валидации
	$(PY) -m src.threshold

leaderboard:     ## Собрать таблицу лидеров из MLflow
	$(PY) -m scripts.leaderboard

promote:         ## Промоутнуть последнюю версию, если она лучше чемпиона
	$(PY) -m scripts.promote

serve:           ## Запустить сервис локально
	uvicorn src.service.app:app --host 0.0.0.0 --port 8000 --reload --no-access-log

docker-build:    ## Собрать образ
	docker build -f docker/Dockerfile -t churn-service:local .

docker-run:      ## Запустить контейнер
	docker run --rm -p 8000:8000 -v $(PWD)/models:/app/models:ro churn-service:local

COMPOSE := docker compose -f docker/docker-compose.yml

up:              ## Поднять стенд
	$(COMPOSE) up -d

up-lite:         ## Поднять облегчённый стенд: api и mlflow на SQLite
	$(COMPOSE) -f docker/docker-compose.lite.yml up -d

down:            ## Погасить стенд, тома сохранить
	$(COMPOSE) down

drift:           ## Отчёт о дрейфе
	$(PY) -m src.data.generate --drift --out data/raw/fresh.csv --n 5000
	$(PY) -m src.monitoring.drift --current data/raw/fresh.csv

retrain:         ## Запустить сценарий автопереобучения
	$(PY) -m src.flows.retrain
