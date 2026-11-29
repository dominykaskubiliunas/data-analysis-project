"""Loading, cleaning and splitting the breast cancer dataset."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA_PATH, SEED, TEST_SIZE

TARGET = "diagnosis"
TARGET_CODE = "diagnosis_code"
# These columns do not contain predictive information.
DROP_COLUMNS = ["id", "Unnamed: 32"]


def load_raw(path=DATA_PATH):
    """Read the CSV file exactly as it is on disk."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    return pd.read_csv(path)


def clean(raw):
    """Drop non-predictive columns and add a numeric target (B = 0, M = 1)."""
    data = raw.drop(columns=DROP_COLUMNS, errors="ignore")
    data[TARGET_CODE] = data[TARGET].map({"B": 0, "M": 1})
    return data


def load_data(path=DATA_PATH):
    """Load and clean the dataset in one step."""
    return clean(load_raw(path))


def features_and_target(data):
    """Split a cleaned DataFrame into the feature matrix X and the 0/1 target y."""
    return data.drop(columns=[TARGET, TARGET_CODE]), data[TARGET_CODE]


def train_test(X, y, test_size=TEST_SIZE, seed=SEED):
    """Stratified train/test split. Returns X_train, X_test, y_train, y_test."""
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
