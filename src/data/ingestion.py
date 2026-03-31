import pandas as pd
from pathlib import Path
from loguru import logger
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import TRAIN_PATH, TEST_PATH, DROP_COLS, TARGET_COL, FAILURE_MODES


def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    logger.info(f"Loading train data from {TRAIN_PATH}")
    train = pd.read_csv(TRAIN_PATH)

    logger.info(f"Loading test data from {TEST_PATH}")
    test = pd.read_csv(TEST_PATH)

    logger.info(f"Train shape: {train.shape} | Test shape: {test.shape}")
    return train, test


def validate_columns(df: pd.DataFrame, name: str) -> None:
    base_cols = [
        "id", "Product ID", "Type",
        "Air temperature [K]", "Process temperature [K]",
        "Rotational speed [rpm]", "Torque [Nm]",
        "Tool wear [min]"
    ]
    train_only_cols = ["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]
    missing_base = [c for c in base_cols if c not in df.columns]
    if missing_base:
        raise ValueError(f"[{name}] Missing columns: {missing_base}")
    if name == "train":
        missing_target = [c for c in train_only_cols if c not in df.columns]
        if missing_target:
            raise ValueError(f"[{name}] Missing target columns: {missing_target}")
    logger.info(f"[{name}] Column validation passed.")

def drop_irrelevant_columns(df: pd.DataFrame) -> pd.DataFrame:
    #Drop id and Product ID no predictive value
    return df.drop(columns=DROP_COLS, errors="ignore")

def encode_type(df: pd.DataFrame) -> pd.DataFrame:
    # Ordinal encode Type: L=0, M=1, H=2
    mapping = {"L": 0, "M": 1, "H": 2}
    df["Type"] = df["Type"].map(mapping)
    return df


def get_features_and_target(df: pd.DataFrame):
    #Split into X (features) and y (target)
    drop = FAILURE_MODES + [TARGET_COL]
    X = df.drop(columns=drop, errors="ignore")
    y = df[TARGET_COL]
    return X, y


def load_and_prepare() -> tuple:
    #Full pipeline: load → validate → clean → encode.
    train, test = load_raw_data()

    validate_columns(train, "train")
    validate_columns(test, "test")

    train = drop_irrelevant_columns(train)
    test = drop_irrelevant_columns(test)

    train = encode_type(train)
    test = encode_type(test)

    logger.info("Data preparation complete.")
    return train, test


if __name__ == "__main__":
    train, test = load_and_prepare()
    print(train.head())
    print(f"\nTrain: {train.shape} | Test: {test.shape}")
    print(f"\nClass distribution:\n{train['Machine failure'].value_counts()}")
