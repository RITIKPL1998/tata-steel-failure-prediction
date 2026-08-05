import numpy as np
import pandas as pd
from loguru import logger


def add_temp_delta(df: pd.DataFrame) -> pd.DataFrame:
    df["temp_delta"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    return df


def add_power(df: pd.DataFrame) -> pd.DataFrame:
    # Mechanical power in watts: P = Torque × angular_velocity
    df["power"] = df["Torque [Nm]"] * (df["Rotational speed [rpm]"] * 2 * np.pi / 60)
    return df


def add_wear_torque(df: pd.DataFrame) -> pd.DataFrame:
    # Combined stress metric from EDA
    df["wear_torque"] = df["Tool wear [min]"] * df["Torque [Nm]"]
    return df


def add_wear_bin(df: pd.DataFrame) -> pd.DataFrame:
    # Tool wear staged into 5 degradation levels (upper bound 301 covers schema max of 300)
    df["wear_bin"] = pd.cut(
        df["Tool wear [min]"],
        bins=[-1, 50, 100, 150, 200, 301],
        labels=[0, 1, 2, 3, 4],
        include_lowest=True,
    ).astype(int)
    return df


def add_rpm_torque(df: pd.DataFrame) -> pd.DataFrame:
    df["rpm_torque"] = df["Rotational speed [rpm]"] * df["Torque [Nm]"]
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = add_temp_delta(df)
    df = add_power(df)
    df = add_wear_torque(df)
    df = add_wear_bin(df)
    df = add_rpm_torque(df)
    logger.info(f"Feature engineering complete. Shape: {df.shape}")
    return df
