# Churn MLOps — предсказание оттока клиентов

Сервис оценивает вероятность ухода клиента телеком-оператора.

## Запуск

```bash
python3.11 -m venv .venv && source .venv/bin/activate
make install && make check
make data && make prepare && make train
```

## Сделано

- занятие 1: конфиг признаков, подготовка данных, единый Pipeline, три модели;
- занятие 2: pre-commit, `.env.example`, работа через ветки.
