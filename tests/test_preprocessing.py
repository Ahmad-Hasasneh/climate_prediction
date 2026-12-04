import numpy as np
import pandas as pd

from climate.data import load_train_test
from climate.preprocessing import day_of_year_features, fit_scaler, make_windows


def toy_series(n_rows: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Features whose value is the row number, so windows are easy to read."""
    rows = np.arange(n_rows, dtype=float)
    return np.column_stack([rows, rows * 10]), rows


def test_window_holds_the_days_just_before_its_target():
    features, target = toy_series()
    inputs, targets, rows = make_windows(features, target, window=3, start=0, stop=10)

    assert inputs.shape == (7, 3, 2)
    assert rows.tolist() == [3, 4, 5, 6, 7, 8, 9]
    assert inputs[0, :, 0].tolist() == [0, 1, 2]
    assert targets[0] == 3
    assert inputs[-1, :, 0].tolist() == [6, 7, 8]
    assert targets[-1] == 9


def test_window_never_contains_the_target_day_or_later():
    features, target = toy_series(30)
    inputs, _, rows = make_windows(features, target, window=5, start=12, stop=30)

    assert (inputs[:, :, 0].max(axis=1) == rows - 1).all()


def test_use_history_decides_whether_the_first_targets_are_kept():
    features, target = toy_series()

    _, _, with_history = make_windows(features, target, 3, start=6, stop=10)
    _, _, without = make_windows(features, target, 3, start=6, stop=10, use_history=False)

    assert with_history.tolist() == [6, 7, 8, 9]
    assert without.tolist() == [9]


def test_day_of_year_features_join_december_to_january():
    dates = pd.DatetimeIndex(["2015-12-31", "2016-01-01", "2016-07-01"])

    new_year_eve, new_year, midsummer = day_of_year_features(dates)

    assert np.linalg.norm(new_year_eve - new_year) < 0.05
    assert np.linalg.norm(midsummer - new_year) > 1.9


def test_scaler_round_trip_returns_the_original_values():
    train, _ = load_train_test()
    scaler = fit_scaler(train)

    restored = scaler.inverse(scaler.transform(train.to_numpy()))

    np.testing.assert_allclose(restored, train.to_numpy())


def test_scaler_uses_only_the_rows_it_is_given():
    train = pd.DataFrame(
        {"meantemp": [10.0, 20.0, 30.0], "humidity": [40.0, 50.0, 60.0], "wind_speed": [0.0, 2.0, 4.0]}
    )
    later = pd.DataFrame({"meantemp": [99.0], "humidity": [99.0], "wind_speed": [99.0]})

    fitted_alone = fit_scaler(train)
    scaled_later = fitted_alone.transform(later.to_numpy())

    # min-max columns map the training range to [0, 1]; wind uses median and IQR
    np.testing.assert_allclose(fitted_alone.transform(train.to_numpy())[:, 0], [0, 0.5, 1])
    np.testing.assert_allclose(fitted_alone.transform(train.to_numpy())[:, 2], [-1, 0, 1])
    # values outside the training range are not clipped or re-fitted
    assert scaled_later[0, 0] > 1


def test_scaling_reproduces_the_first_window_printed_in_the_2024_notebook():
    train, _ = load_train_test(drop_overlap=False)
    train_end = int(len(train) * 0.8)
    scaler = fit_scaler(train.iloc[:train_end])
    features = scaler.transform(train.to_numpy())

    inputs, targets, _ = make_windows(features, features[:, 0], 3, 0, train_end, use_history=False)

    expected = [
        [0.12227074, 0.84037162, -1.01781807],
        [0.04279476, 0.92905405, -0.49615505],
        [0.0356623, 0.86993243, -0.20673127],
    ]
    assert inputs.shape == (1166, 3, 3)
    np.testing.assert_allclose(inputs[0], expected, atol=1e-8)
    np.testing.assert_allclose(targets[0], 0.08151382823871903)
