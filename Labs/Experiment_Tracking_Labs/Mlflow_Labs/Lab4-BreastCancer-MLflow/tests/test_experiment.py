"""Tests for the sweep and the registry. Each test run uses its own temp MLflow store.

Run from the lab folder:  pytest
"""
import sys
from pathlib import Path

import mlflow
import pytest
from mlflow.tracking import MlflowClient
from sklearn.datasets import load_breast_cancer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import experiment  # noqa: E402
import predict  # noqa: E402


@pytest.fixture(scope="module")
def sweep(tmp_path_factory, request):
    tmp = tmp_path_factory.mktemp("mlflow")
    uri = f"sqlite:///{(tmp / 'mlflow.db').as_posix()}"
    # Keep artifacts inside the temp folder too
    request.addfinalizer(lambda: mlflow.set_tracking_uri(None))
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment("test-sweep", artifact_location=(tmp / "artifacts").as_uri())
    best_run_id, version = experiment.run_sweep(
        experiment.QUICK_SPACE, tracking_uri=uri, experiment_name="test-sweep",
        model_name="test-model")
    return uri, best_run_id, version


def test_expand_makes_every_combination():
    combos = experiment.expand({"a": [1, 2], "b": ["x", "y", "z"]})
    assert len(combos) == 6
    assert {"a": 2, "b": "z"} in combos


def test_run_name_lists_only_varying_params():
    grid = {"C": [0.1, 1.0], "kernel": ["rbf"]}
    assert experiment.run_name("svm", {"C": 1.0, "kernel": "rbf"}, grid) == "svm-C=1.0"


def test_one_child_run_per_candidate(sweep):
    uri, _, _ = sweep
    runs = mlflow.search_runs(experiment_names=["test-sweep"])
    children = runs[runs["tags.mlflow.parentRunId"].notna()]
    assert len(children) == len(experiment.QUICK_SPACE)
    assert set(children["tags.model_family"]) == set(experiment.QUICK_SPACE)


def test_runs_log_metrics_and_artifacts(sweep):
    _, best_run_id, _ = sweep
    run = MlflowClient().get_run(best_run_id)
    for metric in ["cv_roc_auc_mean", "test_accuracy", "test_roc_auc", "test_recall_malignant"]:
        assert 0.0 <= run.data.metrics[metric] <= 1.0
    artifacts = {a.path for a in MlflowClient().list_artifacts(best_run_id)}
    assert "confusion_matrix.png" in artifacts
    # MLflow 3 stores models as LoggedModels linked to the run, not as run artifacts
    model = mlflow.sklearn.load_model(f"runs:/{best_run_id}/model")
    assert hasattr(model, "predict_proba")


def test_best_run_has_highest_cv_score(sweep):
    _, best_run_id, _ = sweep
    runs = mlflow.search_runs(experiment_names=["test-sweep"])
    children = runs[runs["tags.mlflow.parentRunId"].notna()]
    top = children.sort_values("metrics.cv_roc_auc_mean", ascending=False).iloc[0]
    assert top["run_id"] == best_run_id


def test_champion_alias_points_at_best_run(sweep):
    _, best_run_id, version = sweep
    mv = MlflowClient().get_model_version_by_alias("test-model", "champion")
    assert str(mv.version) == str(version)
    assert mv.run_id == best_run_id


def test_champion_model_predicts(sweep):
    uri, _, _ = sweep
    model = predict.load_champion(tracking_uri=uri, model_name="test-model")
    data = load_breast_cancer(as_frame=True)
    results = predict.predict(model, data.data.iloc[[0, 19]])
    assert [r["diagnosis"] for r in results] == ["malignant", "benign"]
    assert all(0.0 <= r["p_malignant"] <= 1.0 for r in results)
