# Качество по сегментам

Отложенный тест, 4000 клиентов, общий ROC-AUC **0.8073**. Таблицы строит `python -m scripts.drift_report`.

| Сегмент | Размер | Отток | ROC-AUC | Отклонение | ROC-AUC на дрейфовых | Дрейфующие признаки |
| --- | --- | --- | --- | --- | --- | --- |
| contract_type: month-to-month | 2015 | 28.1% | 0.7783 | -0.0290 | 0.7743 | internet_service, monthly_charges, num_support_calls, total_charges |
| contract_type: one_year | 1095 | 15.6% | 0.8039 | -0.0035 | 0.7683 | internet_service, monthly_charges, num_support_calls, total_charges |
| contract_type: two_year | 890 | 9.7% | 0.7932 | -0.0141 | 0.7547 | internet_service, monthly_charges, num_support_calls, total_charges |
| internet_service: dsl | 1674 | 15.8% | 0.8048 | -0.0025 | 0.7498 | monthly_charges, num_support_calls, total_charges |
| internet_service: fiber | 1664 | 29.8% | 0.7773 | -0.0300 | 0.7757 | contract_type, monthly_charges, num_support_calls, total_charges |
| internet_service: none | 662 | 9.5% | 0.7593 | -0.0480 | 0.7425 | avg_monthly_gb, monthly_charges, num_support_calls, total_charges |
| стаж: 13–48 мес. | 2062 | 21.5% | 0.7671 | -0.0402 | 0.7471 | internet_service, monthly_charges, num_support_calls, total_charges |
| стаж: 1–12 мес. | 657 | 42.0% | 0.7480 | -0.0593 | 0.7503 | churn, internet_service, monthly_charges, num_support_calls, total_charges |
| стаж: 49–200 мес. | 1281 | 8.1% | 0.7686 | -0.0387 | 0.7218 | internet_service, monthly_charges, num_support_calls, total_charges |

- **Внутри любого сегмента ROC-AUC ниже общего.** Это ожидаемо: сам признак сегмента (стаж, контракт)
  сильно влияет на отток, и внутри среза этой подсказки уже нет.
- **Слабее всего новички до 12 месяцев (0.748)** — самый рискованный сегмент, из него уходят 42 %.
  Среднее 0.807 эту просадку прячет.
- **Без интернета (0.759)** — всего 662 клиента и 9,5 % ушедших, оценка шумная.
- **На дрейфовых данных сильнее всего падают клиенты со стажем от 49 месяцев** (0.769 → 0.722) и DSL
  (0.805 → 0.750). У новичков качество не изменилось. Дрейф пришёл ко всем, а ударил не по всем.
- У сегмента «без интернета» сдвинулся и `avg_monthly_gb`, которого нет в общем списке. Это маленький срез,
  и разница похожа на шум.

## Порог в gate

`src/evaluate.py` падает, если в сегменте крупнее 200 клиентов ROC-AUC ниже
`evaluate.min_roc_auc_segment` = 0.70. Проверено: с порогом 0.76 скрипт завершился с кодом 1
и назвал сегменты `none` и `1–12 мес.`.
