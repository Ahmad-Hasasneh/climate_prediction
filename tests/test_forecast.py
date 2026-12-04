import numpy as np

from climate.data import TARGET, load_train_test
from climate.forecast import Config, lstm_forecast, persistence_forecast

TINY = Config(
    window=4,
    units=2,
    batch_size=64,
    max_epochs=1,
    patience=1,
    predict_change=True,
    calendar=True,
    use_history=True,
    drop_overlap=True,
)


def test_train_and_test_dates_do_not_overlap():
    train, test = load_train_test()

    assert train.index.is_unique and test.index.is_unique
    assert train.index.max() < test.index.min()


def test_persistence_predicts_the_previous_day():
    train, test = load_train_test()
    forecast = persistence_forecast()

    assert forecast.test.index.equals(test.index)
    assert forecast.test.iloc[0] == train[TARGET].iloc[-1]
    np.testing.assert_array_equal(forecast.test.to_numpy()[1:], test[TARGET].to_numpy()[:-1])


def test_lstm_forecast_covers_every_test_day_and_is_repeatable():
    _, test = load_train_test()

    first = lstm_forecast(TINY, seed=0)
    second = lstm_forecast(TINY, seed=0)

    assert first.test.index.equals(test.index)
    assert np.isfinite(first.test).all()
    np.testing.assert_allclose(first.test, second.test)
    np.testing.assert_allclose(first.validation, second.validation)
