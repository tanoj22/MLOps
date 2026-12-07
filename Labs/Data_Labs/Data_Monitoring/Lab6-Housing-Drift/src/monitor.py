"""Monitors a house-price model in "production" for data drift with Evidently.

Based on Data_Labs/Data_Monitoring/Evidently_AI Lab1, with these changes:
  - California Housing dataset (20,640 districts) instead of Adult census data
  - A model is trained on the reference data, and its predictions are monitored too
    (prediction drift is an early warning when the true prices arrive later)
  - Three weekly "production" batches, each telling a different story:
      week1_same_region : new districts from the same region      -> healthy
      week2_new_region  : the company expands to Southern CA      -> real drift, model breaks
      week3_income_bug  : an upstream bug multiplies income by 10 -> data-quality incident
  - An alert rule, an HTML report per batch, a JSON summary, and a --fail-on-drift exit code
    so CI or a scheduler can block a bad batch
  - Runs locally: no Evidently Cloud account or token

Run from the lab folder:  python src/monitor.py
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

warnings.filterwarnings("ignore", module="evidently")

TARGET = "MedHouseVal"  # median house value of the district, in $100,000s
FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup",
            "Latitude", "Longitude"]
PREDICTION = "prediction"
REFERENCE_SIZE = 3000
BATCH_SIZE = 3000
SEED = 42
DATASET_DRIFT_SHARE = 0.5  # alert if at least half of the monitored columns drift
REPORT_DIR = Path("reports")


def load_data():
    return fetch_california_housing(as_frame=True).frame


def make_batches(df):
    """Splits the data into the reference set the model is trained on and three production weeks."""
    north = df[df["Latitude"] >= 36].sample(frac=1, random_state=SEED)  # Bay Area and north
    south = df[df["Latitude"] < 36]                                     # LA, San Diego, ...

    reference = north.iloc[:REFERENCE_SIZE]
    income_bug = north.iloc[2 * BATCH_SIZE:3 * BATCH_SIZE].copy()
    income_bug["MedInc"] = income_bug["MedInc"] * 10  # e.g. a unit change upstream
    batches = {
        "week1_same_region": north.iloc[REFERENCE_SIZE:REFERENCE_SIZE + BATCH_SIZE],
        "week2_new_region": south.sample(BATCH_SIZE, random_state=SEED),
        "week3_income_bug": income_bug,
    }
    return reference, batches


def train_model(reference):
    model = HistGradientBoostingRegressor(random_state=SEED)
    model.fit(reference[FEATURES], reference[TARGET])
    return model


def with_predictions(model, df):
    return df.assign(**{PREDICTION: model.predict(df[FEATURES])})


def run_drift_report(reference, current):
    """Evidently compares each column's distribution in `current` against `reference`."""
    definition = DataDefinition(numerical_columns=FEATURES + [PREDICTION])
    return Report([DataDriftPreset()]).run(
        Dataset.from_pandas(current[FEATURES + [PREDICTION]], data_definition=definition),
        Dataset.from_pandas(reference[FEATURES + [PREDICTION]], data_definition=definition),
    )


def summarize(snapshot, current):
    """Turns the Evidently result into the numbers the alert rule needs."""
    metrics = snapshot.dict()["metrics"]
    drift_count = metrics[0]["value"]  # DriftedColumnsCount
    column_scores = {}
    drifted = []
    for metric in metrics[1:]:  # one ValueDrift per column
        column = metric["config"]["column"]
        column_scores[column] = round(float(metric["value"]), 4)
        if metric["value"] >= metric["config"]["threshold"]:
            drifted.append(column)

    prediction_drift = PREDICTION in drifted
    dataset_drift = drift_count["share"] >= DATASET_DRIFT_SHARE
    return {
        "rows": len(current),
        "drifted_columns": drifted,
        "drift_share": round(drift_count["share"], 4),
        "dataset_drift": dataset_drift,
        "prediction_drift": prediction_drift,
        "alert": dataset_drift or prediction_drift,
        # Only possible once the true prices arrive, but shows what the drift alert warned about
        "r2": round(float(r2_score(current[TARGET], current[PREDICTION])), 4),
        "mae": round(float(mean_absolute_error(current[TARGET], current[PREDICTION])), 4),
        "drift_scores": column_scores,
    }


def monitor(batch_names=None, report_dir=REPORT_DIR):
    reference, batches = make_batches(load_data())
    model = train_model(reference)
    reference = with_predictions(model, reference)
    report_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for name, batch in batches.items():
        if batch_names and name not in batch_names:
            continue
        current = with_predictions(model, batch)
        snapshot = run_drift_report(reference, current)
        snapshot.save_html(str(report_dir / f"{name}.html"))
        results[name] = summarize(snapshot, current)

    (report_dir / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def print_table(results):
    print(f"{'batch':<20}{'rows':>6}{'drift share':>13}{'pred drift':>12}{'R2':>8}{'MAE':>7}  status")
    for name, r in results.items():
        status = "ALERT" if r["alert"] else "ok"
        print(f"{name:<20}{r['rows']:>6}{r['drift_share']:>13.2f}{str(r['prediction_drift']):>12}"
              f"{r['r2']:>8.3f}{r['mae']:>7.3f}  {status}")
        print(f"{'':<20}drifted: {', '.join(r['drifted_columns']) or 'none'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", action="append", help="only check this batch (repeatable)")
    parser.add_argument("--fail-on-drift", action="store_true",
                        help="exit with code 1 if any checked batch raises an alert")
    args = parser.parse_args()

    results = monitor(args.batch)
    print_table(results)
    print(f"\nReports written to {REPORT_DIR}/ (open the .html files in a browser)")
    if args.fail_on_drift and any(r["alert"] for r in results.values()):
        print("Drift alert: failing.")
        sys.exit(1)
