"""The LSTM regressor."""

import keras


def build_lstm(window: int, n_features: int, units: int) -> keras.Model:
    """One LSTM layer followed by a single linear output, trained with MSE."""
    model = keras.Sequential(
        [
            keras.Input(shape=(window, n_features)),
            keras.layers.LSTM(units),
            keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    return model
