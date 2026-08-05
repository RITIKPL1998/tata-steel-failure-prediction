import pandas as pd
from loguru import logger


def check_nulls(df: pd.DataFrame, name: str = "data") -> None:
    nulls = df.isnull().sum()
    if nulls.any():
        logger.warning(f"[{name}] Null values found:\n{nulls[nulls > 0]}")
    else:
        logger.info(f"[{name}] No null values — clean.")


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    if removed:
        logger.info(f"Removed {removed} duplicate rows ({before} → {len(df)})")
    return df


def clean(df: pd.DataFrame, name: str = "data") -> pd.DataFrame:
    check_nulls(df, name)
    df = remove_duplicates(df)
    logger.info(f"[{name}] Preprocessing complete. Shape: {df.shape}")
    return df
