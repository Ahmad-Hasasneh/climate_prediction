"""Plot of predicted against actual temperature over the test period."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

INK = "#191919"
SECONDARY_INK = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def plot_test_forecasts(
    actual: pd.Series, panels: list[tuple[str, pd.Series, str]], path: Path
) -> None:
    """Draw one panel per model: its predictions over the actual series.

    `panels` holds (title, predictions, line colour) for each model.
    """
    figure, axes = plt.subplots(
        len(panels), 1, figsize=(10, 3.4 * len(panels)), sharex=True, sharey=True
    )
    for axis, (title, predicted, colour) in zip(axes, panels):
        axis.plot(actual.index, actual, color=INK, linewidth=1.5, label="Actual")
        axis.plot(predicted.index, predicted, color=colour, linewidth=2, label="Predicted")
        axis.set_title(title, loc="left", fontsize=11, color=INK)
        axis.set_ylabel("Daily mean temperature (°C)", color=SECONDARY_INK)
        axis.grid(axis="y", color=GRID, linewidth=1)
        axis.set_axisbelow(True)
        axis.tick_params(colors=SECONDARY_INK, length=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(AXIS)
        axis.legend(loc="upper left", frameon=False, labelcolor=SECONDARY_INK)
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
