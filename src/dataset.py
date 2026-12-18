"""Turn the hourly series into (past window -> next 24 hours) examples, split by time.

A forecast "origin" t is the first hour we predict:
    input  = hours [t - window, t)      (scaled kWh + 4 calendar features)
    target = hours [t, t + 24)          (kWh, unscaled)
Every hour is an origin (stride 1). An origin belongs to the split that contains its
LAST target hour, so no target ever crosses from one split into the next.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import CALENDAR_FEATURES, HORIZON, HOURLY_FILE, MAX_WINDOW, TRAIN_END, VAL_END


@dataclass
class HourlyData:
    """The hourly series and the scaled feature matrix the models read."""
    index: pd.DatetimeIndex      # timestamp of each hour
    kwh: np.ndarray              # (T,) target values in kWh
    features: np.ndarray         # (T, 5) scaled kWh + calendar features
    mean: float                  # training-set mean of kWh (for scaling)
    std: float                   # training-set std of kWh


def load_hourly_data() -> HourlyData:
    """Load data/hourly.parquet and z-score kWh with statistics from the TRAINING period only."""
    df = pd.read_parquet(HOURLY_FILE)
    kwh = df["kwh"].to_numpy(np.float32)
    in_train = df.index <= TRAIN_END
    mean, std = kwh[in_train].mean(), kwh[in_train].std()   # no peeking at val/test
    features = np.column_stack([(kwh - mean) / std, df[CALENDAR_FEATURES]]).astype(np.float32)
    return HourlyData(df.index, kwh, features, float(mean), float(std))


def split_origins(index: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """Forecast origins for train / val / test.

    Origins start at MAX_WINDOW for every window length, so a 24-hour and a 336-hour
    model are scored on exactly the same forecasts.
    """
    t = np.arange(MAX_WINDOW, len(index) - HORIZON + 1)
    first_target, last_target = index[t], index[t + HORIZON - 1]
    train_end, val_end = pd.Timestamp(TRAIN_END), pd.Timestamp(VAL_END)
    return {
        "train": t[last_target <= train_end],
        "val": t[(first_target > train_end) & (last_target <= val_end)],
        "test": t[first_target > val_end],
    }


def make_windows(data: HourlyData, origins: np.ndarray, window: int):
    """Stack inputs X (n, window, 5) and targets Y (n, 24) for the given origins."""
    X = np.stack([data.features[t - window:t] for t in origins])
    Y = np.stack([data.kwh[t:t + HORIZON] for t in origins])
    return X, Y


def targets(data: HourlyData, origins: np.ndarray) -> np.ndarray:
    """Only the (n, 24) true values; used to score forecasts."""
    return np.stack([data.kwh[t:t + HORIZON] for t in origins])
