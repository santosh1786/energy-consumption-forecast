"""Time series data utilities for energy consumption forecasting."""

import pandas as pd
import numpy as np


def load_time_series(filepath: str, date_col: str = "date", value_col: str = "value"):
    df = pd.read_csv(filepath, parse_dates=[date_col])
    df = df.sort_values(date_col).set_index(date_col)
    return df


def create_lag_features(df, value_col, lags=[1, 7, 14, 30]):
    for lag in lags:
        df[f"lag_{lag}"] = df[value_col].shift(lag)
    df["rolling_mean_7"] = df[value_col].rolling(7).mean()
    df["rolling_std_7"] = df[value_col].rolling(7).std()
    df["dayofweek"] = df.index.dayofweek
    df["month"] = df.index.month
    return df.dropna()


def train_test_split_ts(df, test_size=0.2):
    n = len(df)
    split_idx = int(n * (1 - test_size))
    return df.iloc[:split_idx], df.iloc[split_idx:]
