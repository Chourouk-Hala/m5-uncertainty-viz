"""Shared paths, constants and small helpers."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
FIGURES = ROOT / "figures"

SEED = 0
STORE = "CA_1"

# d_1 = 2011-01-29
LAST_DAY = 1941
HORIZON = 28
TEST_START = LAST_DAY - HORIZON + 1          # d_1914
ES_START = TEST_START - 3 * HORIZON          # d_1830..d_1857: early stopping only
K_START = TEST_START - 2 * HORIZON           # d_1858..d_1913: validation metrics and k
K_DAYS = 2 * HORIZON
MIN_LAG = 28                                 # >= HORIZON, so no recursive forecasting

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id"]
CALENDAR_COLS = ["date", "wday", "month", "year", "event_name_1", "snap_CA"]
FEATURES = ["item_id", "dept_id", "wday", "month", "event_name_1", "snap_CA",
            "lag_28", "lag_35", "roll_mean_7", "roll_mean_28"]
CATEGORICAL = ["item_id", "dept_id", "event_name_1"]
