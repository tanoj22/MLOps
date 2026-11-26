"""Loads the current champion model from the MLflow Model Registry and predicts on new samples.

The model is looked up by name and alias, not by run id or file path, so re-running the
experiment and promoting a new version needs no change here.

Run from the lab folder:  python src/predict.py
"""
import mlflow
import pandas as pd
from sklearn.datasets import load_breast_cancer

from experiment import MODEL_NAME, TRACKING_URI

LABELS = {0: "malignant", 1: "benign"}


def load_champion(tracking_uri=TRACKING_URI, model_name=MODEL_NAME):
    mlflow.set_tracking_uri(tracking_uri)
    return mlflow.sklearn.load_model(f"models:/{model_name}@champion")


def predict(model, samples: pd.DataFrame):
    """Returns one {"diagnosis", "p_malignant"} dict per row."""
    proba = model.predict_proba(samples)
    return [{"diagnosis": LABELS[int(p.argmax())], "p_malignant": round(float(p[0]), 4)}
            for p in proba]


if __name__ == "__main__":
    data = load_breast_cancer(as_frame=True)
    # Stand-ins for new patients: one malignant and one benign sample from the dataset
    samples = data.data.iloc[[0, 19]]
    for (idx, actual), result in zip(data.target.iloc[[0, 19]].items(),
                                     predict(load_champion(), samples)):
        print(f"sample {idx}: predicted {result['diagnosis']:<9} "
              f"(p_malignant={result['p_malignant']}), actual {LABELS[actual]}")
