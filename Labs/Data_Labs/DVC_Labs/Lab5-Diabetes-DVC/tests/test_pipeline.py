"""Tests for the pipeline stages and the DVC setup.

Run from the lab folder:  pytest
"""
import hashlib
import math
import sys
from pathlib import Path

import pytest
import yaml

LAB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB / "src"))
import evaluate  # noqa: E402
import get_data  # noqa: E402
import prepare  # noqa: E402
import train  # noqa: E402

PARAMS = yaml.safe_load((LAB / "params.yaml").read_text())


@pytest.fixture(scope="module")
def data():
    df = prepare.validate(get_data.build_dataset())
    return prepare.split(df, PARAMS["prepare"]["test_size"], PARAMS["prepare"]["seed"])


def test_dataset_versions_have_expected_size():
    assert len(get_data.build_dataset(rows=300)) == 300  # version 1
    assert len(get_data.build_dataset()) == 442          # version 2
    assert list(get_data.build_dataset().columns) == prepare.EXPECTED_COLUMNS


def test_raw_file_is_byte_for_byte_reproducible(tmp_path):
    """The same data must always give the same DVC hash, on any OS."""
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    get_data.write_dataset(get_data.build_dataset(), a)
    get_data.write_dataset(get_data.build_dataset(), b)
    assert a.read_bytes() == b.read_bytes()
    assert b"\r\n" not in a.read_bytes()


def test_committed_raw_data_hash_matches_generated(tmp_path):
    """The .dvc file in git points at exactly the data get_data.py produces (v1 or v2)."""
    dvc_file = yaml.safe_load((LAB / "data/raw/diabetes.csv.dvc").read_text())
    hashes = set()
    for rows in (300, None):
        out = tmp_path / f"diabetes_{rows}.csv"
        get_data.write_dataset(get_data.build_dataset(rows), out)
        hashes.add(hashlib.md5(out.read_bytes()).hexdigest())
    assert dvc_file["outs"][0]["md5"] in hashes


def test_validate_rejects_bad_data():
    df = get_data.build_dataset()
    with pytest.raises(ValueError, match="sex"):
        prepare.validate(df.assign(sex=3))
    with pytest.raises(ValueError, match="columns"):
        prepare.validate(df.drop(columns="bmi"))


def test_split_is_deterministic_and_disjoint(data):
    train_df, test_df = data
    assert len(test_df) == math.ceil(442 * PARAMS["prepare"]["test_size"])  # sklearn rounds up
    assert set(train_df.index).isdisjoint(test_df.index)
    again, _ = prepare.split(prepare.validate(get_data.build_dataset()),
                             PARAMS["prepare"]["test_size"], PARAMS["prepare"]["seed"])
    assert again.index.equals(train_df.index)


@pytest.mark.parametrize("model_name", list(train.MODELS))
def test_every_model_beats_predicting_the_mean(data, model_name):
    train_df, test_df = data
    model = train.train(train_df, {**PARAMS["train"], "model": model_name})
    metrics, predictions = evaluate.evaluate(model, test_df)
    assert metrics["r2"] > 0.3  # predicting the mean would give r2 = 0
    assert metrics["rmse"] > metrics["mae"] > 0
    assert list(predictions.columns) == ["actual", "predicted"]
    assert len(predictions) == metrics["n_test"] == len(test_df)


def test_dvc_pipeline_wires_stages_together():
    stages = yaml.safe_load((LAB / "dvc.yaml").read_text())["stages"]
    assert list(stages) == ["prepare", "train", "evaluate"]
    assert "data/raw/diabetes.csv" in stages["prepare"]["deps"]
    assert "models/model.joblib" in stages["train"]["outs"]
    assert "models/model.joblib" in stages["evaluate"]["deps"]
