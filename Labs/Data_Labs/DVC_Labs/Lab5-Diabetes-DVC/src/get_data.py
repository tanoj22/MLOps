"""Writes the raw dataset that DVC versions: data/raw/diabetes.csv.

The Diabetes dataset has 442 patients, 10 baseline measurements each (age, sex, BMI, blood pressure
and six blood serum values), and the target is a measure of disease progression one year later.

To simulate data arriving over time, --rows keeps only the first N patients:
    python src/get_data.py --rows 300   # version 1: the first 300 patients
    python src/get_data.py              # version 2: all 442 patients

The file is written byte-for-byte the same on every machine, so its DVC hash is reproducible.
"""
import argparse
from pathlib import Path

from sklearn.datasets import load_diabetes

RAW_PATH = Path("data/raw/diabetes.csv")

# sklearn's short names for the six blood serum measurements
COLUMN_NAMES = {
    "s1": "total_cholesterol", "s2": "ldl", "s3": "hdl",
    "s4": "chol_hdl_ratio", "s5": "log_triglycerides", "s6": "blood_sugar",
    "target": "progression",
}


def build_dataset(rows=None):
    df = load_diabetes(as_frame=True, scaled=False).frame.rename(columns=COLUMN_NAMES)
    return df if rows is None else df.head(rows)


def write_dataset(df, path=RAW_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    # "\n" line endings on every OS, so Windows and Linux produce the same file (and DVC hash)
    df.to_csv(path, index=False, lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=None, help="keep only the first N patients")
    args = parser.parse_args()
    df = build_dataset(args.rows)
    write_dataset(df)
    print(f"Wrote {len(df)} patients to {RAW_PATH}")
