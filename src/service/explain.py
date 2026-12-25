from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

TOP = 5
NOTES = {
    "linear_contribution": "Вклад признаков в логит именно для этого клиента: "
    "плюс повышает риск, минус снижает.",
    "global_importance": "Важность признаков для модели в целом, НЕ для этого клиента: "
    "знак и причина конкретного ответа отсюда не следуют.",
}


def explain_row(pipe: Pipeline, row: pd.DataFrame) -> tuple[str, list[tuple[str, float]]]:
    preprocess, model = pipe.named_steps["preprocess"], pipe.named_steps["model"]
    names = [n.split("__", 1)[1] for n in preprocess.get_feature_names_out()]
    if hasattr(model, "coef_"):
        method = "linear_contribution"
        values = model.coef_[0] * preprocess.transform(row)[0]
    else:
        method = "global_importance"
        values = model.feature_importances_
    order = np.argsort(-np.abs(values))[:TOP]
    return method, [(names[i], round(float(values[i]), 6)) for i in order]
