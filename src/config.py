"""Shared settings: file locations, the chronological split and the forecast horizon.

Every script imports its constants from here, so the split and the paths are defined once.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_ZIP = DATA_DIR / "household_power_consumption.zip"
RAW_TXT = DATA_DIR / "household_power_consumption.txt"
HOURLY_FILE = DATA_DIR / "hourly.parquet"

RESULTS_DIR = ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"            # one JSON per training run (scores, settings, history)
PRED_DIR = RESULTS_DIR / "predictions"     # test-set forecasts (.npy) used for error analysis
TABLES_DIR = RESULTS_DIR / "tables"        # CSV tables used in the report
FIG_DIR = ROOT / "figures"

DATA_URL = ("https://archive.ics.uci.edu/static/public/235/"
            "individual+household+electric+power+consumption.zip")

# ---------------------------------------------------------------- forecasting task
HORIZON = 24                 # predict the next 24 hours
DEFAULT_WINDOW = 168         # look back 7 days (168 hours)
MAX_WINDOW = 336             # longest window tried; fixes the forecast origins for all windows

# Chronological split, by the timestamp of the LAST target hour of each forecast.
TRAIN_END = "2009-12-31 23:00"   # train:      Dec 2006 - Dec 2009
VAL_END = "2010-06-30 23:00"     # validation: Jan 2010 - Jun 2010
                                 # test:       Jul 2010 - Nov 2010 (never used for any choice)

# Calendar features added next to the scaled consumption value.
CALENDAR_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]
