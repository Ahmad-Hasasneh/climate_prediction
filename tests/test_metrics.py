import pytest

from climate.metrics import mae, rmse


def test_rmse_and_mae_on_known_errors():
    actual = [20.0, 22.0, 25.0, 30.0]
    predicted = [20.0, 20.0, 26.0, 34.0]  # errors: 0, 2, -1, -4

    assert rmse(actual, predicted) == pytest.approx((21 / 4) ** 0.5)
    assert mae(actual, predicted) == pytest.approx(7 / 4)


def test_perfect_prediction_scores_zero():
    assert rmse([1.0, 2.0], [1.0, 2.0]) == 0
    assert mae([1.0, 2.0], [1.0, 2.0]) == 0
