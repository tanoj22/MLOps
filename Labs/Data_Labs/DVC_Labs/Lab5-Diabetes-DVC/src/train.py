"""Stage 2 (train): fits the model chosen in params.yaml.

Reads:  data/processed/train.csv, params.yaml (train section)
Writes: models/model.joblib
"""
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TRAIN_PATH = Path("data/processed/train.csv")
MODEL_PATH = Path("models/model.joblib")
TARGET = "progression"

MODELS = {
    "ridge": Ridge,
    "random_forest": RandomForestRegressor,
    "gradient_boosting": GradientBoostingRegressor,
}


def build_model(params):
    """params is the train section of params.yaml: the model name plus each model's settings."""
    name = params["model"]
    settings = dict(params.get(name) or {})
    if name != "ridge":
        settings["random_state"] = params["seed"]
    return Pipeline([("scaler", StandardScaler()), ("model", MODELS[name](**settings))])


def train(df, params):
    model = build_model(params)
    model.fit(df.drop(columns=TARGET), df[TARGET])
    return model


if __name__ == "__main__":
    params = yaml.safe_load(open("params.yaml"))["train"]
    model = train(pd.read_csv(TRAIN_PATH), params)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"train: fitted {params['model']} -> {MODEL_PATH}")
