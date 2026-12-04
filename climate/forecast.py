"""One-day-ahead forecasts: the persistence baseline and the LSTM."""

from dataclasses import dataclass
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from climate.data import DATA_DIR, TARGET, load_train_test
from climate.model import build_lstm
from climate.preprocessing import day_of_year_features, fit_scaler, make_windows

TRAIN_FRACTION = 0.8  # first 80% of the training file trains, the rest validates


@dataclass(frozen=True)
class Config:
    """Settings of one LSTM experiment."""

    window: int  # days of history fed to the model
    units: int  # LSTM hidden size
    batch_size: int
    max_epochs: int
    patience: int  # early-stopping patience on validation loss, in epochs
    predict_change: bool  # learn (tomorrow - today) instead of tomorrow's level
    calendar: bool  # add day-of-year sine and cosine as inputs
    use_history: bool  # let validation/test windows reach back into earlier rows
    drop_overlap: bool  # drop the training row that shares a date with the test file


# The settings of the 2024 notebook.
ORIGINAL_2024 = Config(
    window=3,
    units=100,
    batch_size=1,
    max_epochs=30,
    patience=10,
    predict_change=False,
    calendar=False,
    use_history=False,
    drop_overlap=False,
)

# Chosen in 2026 by validation RMSE only; see the README.
IMPROVED_2026 = Config(
    window=7,
    units=16,
    batch_size=32,
    max_epochs=200,
    patience=20,
    predict_change=True,
    calendar=True,
    use_history=True,
    drop_overlap=True,
)


@dataclass(frozen=True)
class Forecast:
    """One-day-ahead predictions in degrees Celsius, indexed by target date."""

    validation: pd.Series
    test: pd.Series


def persistence_forecast(data_dir: Path = DATA_DIR) -> Forecast:
    """Naive baseline: tomorrow's mean temperature equals today's."""
    train, test = load_train_test(data_dir)
    previous_day = pd.concat([train, test])[TARGET].shift(1)
    validation_start = int(len(train) * TRAIN_FRACTION)
    return Forecast(
        validation=previous_day.iloc[validation_start : len(train)],
        test=previous_day.iloc[len(train) :],
    )


def lstm_forecast(config: Config, seed: int, data_dir: Path = DATA_DIR) -> Forecast:
    """Train one LSTM and return its validation and test predictions.

    The training file is split by time: the first 80% trains the model, the
    last 20% is the validation set used for early stopping. The scaler is
    fitted on the training part only. The test file is used for prediction
    only.
    """
    keras.utils.set_random_seed(seed)

    train, test = load_train_test(data_dir, drop_overlap=config.drop_overlap)
    frame = pd.concat([train, test])
    train_end = int(len(train) * TRAIN_FRACTION)
    validation_end = len(train)
    temperature = frame[TARGET].to_numpy()
    target_column = frame.columns.get_loc(TARGET)

    scaler = fit_scaler(frame.iloc[:train_end])
    features = scaler.transform(frame.to_numpy())
    if config.predict_change:
        change = np.diff(temperature, prepend=temperature[0])
        change_scale = change[1:train_end].std()
        target = change / change_scale
    else:
        target = features[:, target_column]
    if config.calendar:
        features = np.column_stack([features, day_of_year_features(frame.index)])

    def windows(start: int, stop: int, use_history: bool):
        return make_windows(features, target, config.window, start, stop, use_history)

    x_train, y_train, _ = windows(0, train_end, use_history=False)
    x_val, y_val, val_rows = windows(train_end, validation_end, config.use_history)
    x_test, _, test_rows = windows(validation_end, len(frame), config.use_history)

    model = build_lstm(config.window, features.shape[1], config.units)
    model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=config.max_epochs,
        batch_size=config.batch_size,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=config.patience, restore_best_weights=True
            )
        ],
        verbose=0,
    )

    def predict_celsius(inputs: np.ndarray, rows: np.ndarray) -> pd.Series:
        output = model.predict(inputs, verbose=0)[:, 0]
        if config.predict_change:
            celsius = temperature[rows - 1] + output * change_scale
        else:
            celsius = output * scaler.scale[target_column] + scaler.center[target_column]
        return pd.Series(celsius, index=frame.index[rows])

    return Forecast(
        validation=predict_celsius(x_val, val_rows),
        test=predict_celsius(x_test, test_rows),
    )
