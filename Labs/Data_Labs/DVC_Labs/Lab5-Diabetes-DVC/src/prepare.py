"""Stage 1 (prepare): validates the raw data and splits it into train and test sets.

Reads:  data/raw/diabetes.csv, params.yaml (prepare section)
Writes: data/processed/train.csv, data/processed/test.csv
"""
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

RAW_PATH = Path("data/raw/diabetes.csv")
OUT_DIR = Path("data/processed")
TARGET = "progression"
EXPECTED_COLUMNS = ["age", "sex", "bmi", "bp", "total_cholesterol", "ldl", "hdl",
                    "chol_hdl_ratio", "log_triglycerides", "blood_sugar", TARGET]


def validate(df):
    """Fails the pipeline early if the data doesn't look like what the model expects."""
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"unexpected columns: {list(df.columns)}")
    if df.isna().any().any():
        raise ValueError("raw data has missing values")
    if not df["sex"].isin([1, 2]).all():
        raise ValueError("sex must be coded 1 or 2")
    if (df[["age", "bmi", "bp", TARGET]] <= 0).any().any():
        raise ValueError("age, bmi, bp and progression must be positive")
    return df.drop_duplicates()


def split(df, test_size, seed):
    return train_test_split(df, test_size=test_size, random_state=seed)


if __name__ == "__main__":
    params = yaml.safe_load(open("params.yaml"))["prepare"]
    df = validate(pd.read_csv(RAW_PATH))
    train, test = split(df, params["test_size"], params["seed"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT_DIR / "train.csv", index=False, lineterminator="\n")
    test.to_csv(OUT_DIR / "test.csv", index=False, lineterminator="\n")
    print(f"prepare: {len(df)} patients -> {len(train)} train / {len(test)} test")
