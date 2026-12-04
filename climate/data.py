"""Load the daily climate CSV files."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TARGET = "meantemp"
FEATURES = [TARGET, "humidity", "wind_speed"]


def load_csv(path: Path) -> pd.DataFrame:
    """Read one CSV into a date-indexed frame holding the model's columns.

    `meanpressure` is left out, as in the 2024 notebook: it contains
    impossible readings (from -3 to 7679 hPa).
    """
    frame = pd.read_csv(path, parse_dates=["date"], index_col="date")
    return frame[FEATURES]


def load_train_test(
    data_dir: Path = DATA_DIR, drop_overlap: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the (train, test) frames.

    The training file ends with a row dated 2017-01-01, which is also the
    first date of the test file but with different values. With
    `drop_overlap` that row is removed so each date appears once.
    """
    train = load_csv(data_dir / "DailyClimateTrain.csv")
    test = load_csv(data_dir / "DailyClimateTest.csv")
    if drop_overlap:
        train = train[~train.index.isin(test.index)]
    return train, test
