"""Runs a model-selection sweep on the breast cancer dataset and tracks every run in MLflow.

Based on Experiment_Tracking_Labs/Mlflow_Labs Lab1 (tracking basics) and Lab2 (Model Registry),
with these changes:
  - Breast Cancer Wisconsin dataset (30 features, malignant vs benign) instead of wine quality
  - A sweep of 4 model families x several hyperparameters, each one a nested MLflow run
  - The best model is chosen by 5-fold cross-validated ROC-AUC on the training set, not the test set
  - Logs a confusion matrix image and a model signature with every run
  - The winner is registered in the Model Registry under the alias "champion"

Run from the lab folder:  python src/experiment.py
Then open the UI with:    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import argparse
import itertools
import time

import matplotlib
matplotlib.use("Agg")  # no display needed, we only save images
import matplotlib.pyplot as plt
import mlflow
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "breast-cancer-model-selection"
MODEL_NAME = "breast-cancer-classifier"
MALIGNANT = 0  # in sklearn's dataset 0 = malignant, 1 = benign

# MLflow saves sklearn models with skops (safer than pickle), which refuses some sklearn internals
# unless they are listed as trusted: the random forest's trees and the SVM's calibration wrapper.
# We trained these models ourselves, so we trust exactly these types.
SKOPS_TRUSTED_TYPES = [
    "sklearn.tree._tree.Tree",
    "sklearn.calibration._CalibratedClassifier",
    "sklearn.calibration._SigmoidCalibration",
]


def calibrated_svm(**params):
    """An SVM with probability outputs. SVC has no predict_proba of its own, and
    SVC(probability=True) is deprecated since scikit-learn 1.9, so it is calibrated instead."""
    return CalibratedClassifierCV(SVC(**params), ensemble=False)


# Each model family and the hyperparameter values to try (every combination becomes one run).
SEARCH_SPACE = {
    "logistic_regression": (LogisticRegression, {"C": [0.01, 0.1, 1.0, 10.0], "max_iter": [5000]}),
    "random_forest": (RandomForestClassifier, {"n_estimators": [50, 200], "max_depth": [None, 5],
                                               "random_state": [42]}),
    "svm": (calibrated_svm, {"C": [0.1, 1.0, 10.0], "kernel": ["rbf"], "random_state": [42]}),
    "knn": (KNeighborsClassifier, {"n_neighbors": [3, 7, 15]}),
}

# A small space for the tests: one setting per family.
QUICK_SPACE = {name: (cls, {k: v[:1] for k, v in grid.items()})
               for name, (cls, grid) in SEARCH_SPACE.items()}


def load_data():
    data = load_breast_cancer(as_frame=True)
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
    )
    return X_train, X_test, y_train, y_test


def expand(grid):
    """{"C": [1, 10], "kernel": ["rbf"]} -> [{"C": 1, "kernel": "rbf"}, {"C": 10, "kernel": "rbf"}]"""
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*grid.values())]


def test_metrics(pipeline, X_test, y_test):
    pred = pipeline.predict(X_test)
    proba_benign = pipeline.predict_proba(X_test)[:, 1]
    return {
        "test_accuracy": accuracy_score(y_test, pred),
        "test_roc_auc": roc_auc_score(y_test, proba_benign),
        # Missing a malignant tumour is the costly mistake, so precision/recall are for malignant.
        "test_recall_malignant": recall_score(y_test, pred, pos_label=MALIGNANT),
        "test_precision_malignant": precision_score(y_test, pred, pos_label=MALIGNANT),
        "test_f1": f1_score(y_test, pred, average="macro"),
    }


def log_confusion_matrix(pipeline, X_test, y_test):
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_estimator(pipeline, X_test, y_test,
                                          display_labels=["malignant", "benign"], ax=ax,
                                          colorbar=False)
    fig.tight_layout()
    mlflow.log_figure(fig, "confusion_matrix.png")
    plt.close(fig)


def run_name(family, params, grid):
    """Names a run after the hyperparameters that vary, e.g. "svm-C=10.0"."""
    varying = [f"{k}={params[k]}" for k, values in grid.items() if len(values) > 1]
    return "-".join([family, *varying])


def train_one(family, model_cls, params, name, data):
    """Trains one configuration inside a nested MLflow run and returns its run id and CV score."""
    X_train, X_test, y_train, y_test = data
    with mlflow.start_run(run_name=name, nested=True) as run:
        pipeline = Pipeline([("scaler", StandardScaler()), ("model", model_cls(**params))])

        start = time.perf_counter()
        cv_auc = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="roc_auc")
        pipeline.fit(X_train, y_train)
        train_time = time.perf_counter() - start

        mlflow.set_tag("model_family", family)
        mlflow.log_params(params)
        mlflow.log_metrics({
            "cv_roc_auc_mean": cv_auc.mean(),
            "cv_roc_auc_std": cv_auc.std(),
            "train_time_s": train_time,
            **test_metrics(pipeline, X_test, y_test),
        })
        log_confusion_matrix(pipeline, X_test, y_test)
        model_info = mlflow.sklearn.log_model(
            pipeline, name="model",
            signature=infer_signature(X_train, pipeline.predict(X_train)),
            input_example=X_train.head(3),
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
        print(f"  {name:<46} cv_roc_auc={cv_auc.mean():.4f}")
        return run.info.run_id, cv_auc.mean(), model_info.model_uri


def register_champion(model_uri, model_name):
    """Registers the model and points the "champion" alias at the new version."""
    version = mlflow.register_model(model_uri, model_name)
    MlflowClient().set_registered_model_alias(model_name, "champion", version.version)
    return version.version


def run_sweep(search_space=SEARCH_SPACE, tracking_uri=TRACKING_URI,
              experiment_name=EXPERIMENT_NAME, model_name=MODEL_NAME):
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    data = load_data()

    with mlflow.start_run(run_name=f"sweep-{time.strftime('%Y%m%d-%H%M%S')}"):
        results = [train_one(family, cls, params, run_name(family, params, grid), data)
                   for family, (cls, grid) in search_space.items()
                   for params in expand(grid)]

        best_run_id, best_score, best_model_uri = max(results, key=lambda r: r[1])
        version = register_champion(best_model_uri, model_name)

        mlflow.log_params({"n_candidates": len(results), "selection_metric": "cv_roc_auc_mean"})
        mlflow.log_metric("best_cv_roc_auc", best_score)
        mlflow.set_tag("best_run_id", best_run_id)

    print(f"Best run {best_run_id} (cv_roc_auc={best_score:.4f}) "
          f"registered as {model_name} v{version} @champion")
    return best_run_id, version


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="one setting per model family")
    args = parser.parse_args()
    run_sweep(QUICK_SPACE if args.quick else SEARCH_SPACE)
