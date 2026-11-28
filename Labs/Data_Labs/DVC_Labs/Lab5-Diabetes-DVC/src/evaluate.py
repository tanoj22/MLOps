"""Stage 3 (evaluate): scores the model on the test set.

Reads:  models/model.joblib, data/processed/test.csv
Writes: metrics.json (tracked by `dvc metrics`)
        plots/predictions.csv (actual vs predicted, drawn by `dvc plots`)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TEST_PATH = Path("data/processed/test.csv")
MODEL_PATH = Path("models/model.joblib")
METRICS_PATH = Path("metrics.json")
PLOT_PATH = Path("plots/predictions.csv")
TARGET = "progression"


def evaluate(model, df):
    y_true = df[TARGET]
    y_pred = model.predict(df.drop(columns=TARGET))
    metrics = {
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "n_test": len(df),
    }
    predictions = pd.DataFrame({"actual": y_true.to_numpy(), "predicted": y_pred.round(2)})
    return metrics, predictions


if __name__ == "__main__":
    metrics, predictions = evaluate(joblib.load(MODEL_PATH), pd.read_csv(TEST_PATH))
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", newline="\n")  # same bytes on any OS
    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(PLOT_PATH, index=False, lineterminator="\n")
    print(f"evaluate: {metrics}")
