# Эксперименты

Данные: 20 000 строк, `seed: 42`, метрики на **валидации**, порог F1 — 0.5.
Менялся только `params.yaml` (`train.model` и секция модели), код не трогался.

## Занятие 1. Три модели

| Модель | Параметры | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|---|
| logreg | C=1.0, max_iter=1000 | 0.8086 | 0.5193 | 0.3875 |
| random_forest | n_estimators=300, max_depth=12, min_samples_leaf=5 | 0.7982 | 0.4935 | 0.3712 |
| gradient_boosting | n_estimators=200, learning_rate=0.05, max_depth=3 | 0.8044 | 0.5017 | 0.3738 |

**Почему при ROC-AUC ≈ 0.8 F1 всего ≈ 0.39.** ROC-AUC оценивает порядок: насколько часто
уходящий клиент получает вероятность выше, чем остающийся. От порога она не зависит. F1 считается
после порога 0.5, а уходит только ~21 % клиентов, поэтому честные вероятности почти всегда меньше 0.5:
модель редко говорит «уйдёт», полнота низкая, F1 проседает. Модель ранжирует хорошо, а порог 0.5
для этой задачи просто неподходящий — его надо подбирать по валидации (занятие 6).

## Занятие 3. Три модели × два набора гиперпараметров

| # | Модель | Параметры | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|---|---|
| 1 | logreg | C=1.0 | 0.8086 | 0.5193 | 0.3875 |
| 2 | logreg | C=0.01 | 0.8093 | 0.5216 | 0.3602 |
| 3 | random_forest | n_estimators=300, max_depth=12, min_samples_leaf=5 | 0.7982 | 0.4935 | 0.3712 |
| 4 | random_forest | n_estimators=500, max_depth=8, min_samples_leaf=20 | 0.8026 | 0.4965 | 0.3398 |
| 5 | gradient_boosting | n_estimators=200, learning_rate=0.05, max_depth=3 | 0.8044 | 0.5017 | 0.3738 |
| 6 | gradient_boosting | n_estimators=400, learning_rate=0.1, max_depth=3 | 0.7887 | 0.4847 | 0.3746 |

**Почему вести таблицу руками уже неудобно.** Каждую строку приходится переписывать из JSON, который
следующий прогон затирает; опечатку никто не заметит. В таблице нет коммита, версии данных и самой
модели, поэтому строку нельзя воспроизвести. Сортировка и сравнение параметров — глазами.

**Что хочется автоматизировать:** запись параметров и метрик в момент обучения, привязку к git sha
и хешу данных, хранение модели и графиков рядом с прогоном, сортировку и сравнение прогонов.

## Занятие 5. Сравнение через `dvc metrics diff`

Каждый эксперимент — отдельный коммит с `dvc repro`. `train_metrics` — валидация, `eval_metrics` — тест.

**Эксперимент 1: learning_rate 0.05 → 0.1 (gradient_boosting)**

| Path                       | Metric          | HEAD~1   | после      | Change   |
|----------------------------|-----------------|----------|-------------|----------|
| reports/train_metrics.json | f1              | 0.37377  | 0.36423     | -0.00954 |
| reports/train_metrics.json | pr_auc          | 0.50166  | 0.49562     | -0.00604 |
| reports/train_metrics.json | roc_auc         | 0.80438  | 0.79726     | -0.00712 |
| reports/eval_metrics.json  | metrics.f1      | 0.39676  | 0.4126      | 0.01584  |
| reports/eval_metrics.json  | metrics.pr_auc  | 0.51453  | 0.50718     | -0.00735 |
| reports/eval_metrics.json  | metrics.roc_auc | 0.79944  | 0.79536     | -0.00408 |

**Эксперимент 2: gradient_boosting → random_forest (300 деревьев, max_depth=8, min_samples_leaf=20)**

| Path                       | Metric          | HEAD~1   | после      | Change   |
|----------------------------|-----------------|----------|-------------|----------|
| reports/eval_metrics.json  | metrics.f1      | 0.4126   | 0.34957     | -0.06303 |
| reports/eval_metrics.json  | metrics.pr_auc  | 0.50718  | 0.5064      | -0.00078 |
| reports/eval_metrics.json  | metrics.roc_auc | 0.79536  | 0.79777     | 0.00241  |
| reports/train_metrics.json | f1              | 0.36423  | 0.33333     | -0.03089 |
| reports/train_metrics.json | pr_auc          | 0.49562  | 0.49685     | 0.00122  |
| reports/train_metrics.json | roc_auc         | 0.79726  | 0.80247     | 0.00521  |

**Эксперимент 3: random_forest → logreg (C=0.01)**

| Path                       | Metric          | HEAD~1   | после      | Change   |
|----------------------------|-----------------|----------|-------------|----------|
| reports/eval_metrics.json  | metrics.f1      | 0.34957  | 0.38781     | 0.03824  |
| reports/eval_metrics.json  | metrics.pr_auc  | 0.5064   | 0.52751     | 0.02111  |
| reports/eval_metrics.json  | metrics.roc_auc | 0.79777  | 0.80731     | 0.00954  |
| reports/train_metrics.json | f1              | 0.33333  | 0.36021     | 0.02687  |
| reports/train_metrics.json | pr_auc          | 0.49685  | 0.52159     | 0.02474  |
| reports/train_metrics.json | roc_auc         | 0.80247  | 0.80933     | 0.00687  |

Вывод: простая logreg обходит оба ансамбля и на валидации, и на тесте — зависимость в данных близка к
линейной в логитах, а увеличение learning_rate бустинга только переобучает его.
