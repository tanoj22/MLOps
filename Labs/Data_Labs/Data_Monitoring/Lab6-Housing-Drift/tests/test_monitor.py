"""Tests for the drift monitor.

Run from the lab folder:  pytest
"""
import json
import sys
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "src"))
import monitor  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return monitor.make_batches(monitor.load_data())


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    out = tmp_path_factory.mktemp("reports")
    return monitor.monitor(report_dir=out), out


def test_batches_have_expected_size_and_regions(data):
    reference, batches = data
    assert len(reference) == monitor.REFERENCE_SIZE
    assert (reference["Latitude"] >= 36).all()
    assert (batches["week1_same_region"]["Latitude"] >= 36).all()
    assert (batches["week2_new_region"]["Latitude"] < 36).all()


def test_batches_never_overlap_the_reference(data):
    reference, batches = data
    for batch in batches.values():
        assert set(batch.index).isdisjoint(reference.index)


def test_income_bug_only_changes_income(data):
    reference, batches = data
    bug = batches["week3_income_bug"]
    assert bug["MedInc"].median() > 5 * reference["MedInc"].median()
    assert bug["HouseAge"].median() == pytest.approx(reference["HouseAge"].median(), abs=3)


def test_model_fits_reference_well(data):
    reference, _ = data
    model = monitor.train_model(reference)
    from sklearn.metrics import r2_score
    assert r2_score(reference[monitor.TARGET], model.predict(reference[monitor.FEATURES])) > 0.8


def test_same_region_batch_is_healthy(results):
    week1 = results[0]["week1_same_region"]
    assert not week1["alert"]
    assert week1["drift_share"] < monitor.DATASET_DRIFT_SHARE
    assert week1["r2"] > 0.7


def test_new_region_raises_dataset_drift(results):
    week2 = results[0]["week2_new_region"]
    assert week2["alert"] and week2["dataset_drift"]
    assert {"Latitude", "Longitude"} <= set(week2["drifted_columns"])
    assert week2["r2"] < results[0]["week1_same_region"]["r2"]


def test_income_bug_is_caught_by_prediction_drift(results):
    """Only 2 of 9 columns drift, so the dataset-level rule alone would miss it."""
    week3 = results[0]["week3_income_bug"]
    assert not week3["dataset_drift"]
    assert week3["prediction_drift"] and week3["alert"]
    assert "MedInc" in week3["drifted_columns"]


def test_reports_and_summary_are_written(results):
    summary, out = results
    for name in summary:
        html = (out / f"{name}.html").read_text(encoding="utf-8")
        assert "<html" in html and "MedInc" in html and len(html) > 100_000
    saved = json.loads((out / "summary.json").read_text())
    assert {k: v["alert"] for k, v in saved.items()} == {k: v["alert"] for k, v in summary.items()}
