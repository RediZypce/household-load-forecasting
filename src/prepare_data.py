"""Clean the raw minute-level readings and build the hourly series the models use.

Steps
1. Read the raw file ('?' marks a missing reading) and index it by timestamp.
2. Fill short gaps (<= 60 min) by linear interpolation.
3. Fill long outages with the same minute one week earlier (repeated up to 4 weeks back),
   which keeps the household's weekly routine instead of drawing a straight line.
4. Average each hour: mean kW over one hour = kWh used in that hour.
5. Keep whole days only and add hour-of-day / day-of-week as sine-cosine pairs.

Output: data/hourly.parquet and results/data_stats.json
Usage:  python src/prepare_data.py
"""
import json

import numpy as np
import pandas as pd

from config import HOURLY_FILE, RAW_TXT, RESULTS_DIR

MINUTES_PER_WEEK = 7 * 24 * 60
SHORT_GAP_LIMIT = 60          # minutes; longer gaps are treated as outages
WEEKS_TO_LOOK_BACK = 4
FIRST_FULL_DAY, LAST_FULL_HOUR = "2006-12-17", "2010-11-25 23:00"


def load_raw_power(path=RAW_TXT) -> pd.Series:
    """Return Global_active_power (kW) as a per-minute series; missing minutes are NaN."""
    raw = pd.read_csv(path, sep=";", na_values="?", low_memory=False)
    raw.index = pd.to_datetime(raw["Date"] + " " + raw["Time"], format="%d/%m/%Y %H:%M:%S")
    power = raw["Global_active_power"].astype(float)
    return power.asfreq("min")          # makes any absent timestamp an explicit NaN


def fill_missing(power: pd.Series) -> tuple[pd.Series, int]:
    """Interpolate short gaps, copy last week's values into long outages.

    Returns the filled series and the number of minutes that belonged to long outages.
    """
    filled = power.interpolate(limit=SHORT_GAP_LIMIT, limit_area="inside")
    long_gap_minutes = int(filled.isna().sum())
    for _ in range(WEEKS_TO_LOOK_BACK):
        filled = filled.fillna(filled.shift(MINUTES_PER_WEEK))
    return filled.bfill(), long_gap_minutes   # bfill only touches the very first week


def to_hourly_with_calendar(filled: pd.Series) -> pd.DataFrame:
    """Hourly kWh plus cyclic calendar features (23:00 and 00:00 end up close together)."""
    hourly = filled.resample("h").mean().to_frame("kwh")
    hourly = hourly.loc[FIRST_FULL_DAY:LAST_FULL_HOUR]          # drop the partial first/last day
    hour, weekday = hourly.index.hour, hourly.index.dayofweek
    hourly["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    hourly["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    hourly["dow_sin"] = np.sin(2 * np.pi * weekday / 7)
    hourly["dow_cos"] = np.cos(2 * np.pi * weekday / 7)
    return hourly


def main() -> None:
    power = load_raw_power()
    stats = {"minutes": int(len(power)), "missing_minutes": int(power.isna().sum())}
    stats["missing_pct"] = round(100 * stats["missing_minutes"] / stats["minutes"], 2)

    filled, stats["long_gap_minutes"] = fill_missing(power)
    hourly = to_hourly_with_calendar(filled)

    stats["hours"] = int(len(hourly))
    stats["start"], stats["end"] = str(hourly.index[0]), str(hourly.index[-1])
    stats["kwh_mean"] = round(float(hourly.kwh.mean()), 3)
    stats["kwh_p99"] = round(float(hourly.kwh.quantile(0.99)), 3)

    hourly.to_parquet(HOURLY_FILE)
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "data_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
