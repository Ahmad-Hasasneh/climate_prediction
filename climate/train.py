"""Train and evaluate every method, then save the metrics and a plot.

Run from the repository root:

    python -m climate.train
"""

import argparse
import json
import platform
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

from climate.data import TARGET, load_train_test
from climate.forecast import (
    IMPROVED_2026,
    ORIGINAL_2024,
    Forecast,
    lstm_forecast,
    persistence_forecast,
)
from climate.metrics import mae, rmse
from climate.plots import plot_test_forecasts

PERSISTENCE = "Persistence (tomorrow = today)"
LSTM_CONFIGS = {
    "LSTM, 2024 notebook settings": ORIGINAL_2024,
    "LSTM, 2026 settings": IMPROVED_2026,
}
LINE_COLOURS = {"LSTM, 2024 notebook settings": "#f47230", "LSTM, 2026 settings": "#257de0"}


def shared_dates(forecasts: list[pd.Series]) -> pd.DatetimeIndex:
    """Dates that every forecast covers, so all methods are scored on the same days."""
    dates = forecasts[0].index
    for forecast in forecasts[1:]:
        dates = dates.intersection(forecast.index)
    return dates


def score(actual: pd.Series, runs: list[pd.Series], dates: pd.DatetimeIndex) -> dict:
    """RMSE and MAE over `dates`: mean and sample standard deviation across runs."""
    result = {}
    for name, metric in (("rmse", rmse), ("mae", mae)):
        values = [metric(actual[dates], run[dates]) for run in runs]
        result[f"{name}_mean"] = float(np.mean(values))
        result[f"{name}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        result[f"{name}_per_run"] = values
    return result


def print_table(metrics: dict) -> None:
    columns = (("test", "rmse"), ("test", "mae"), ("validation", "rmse"))
    print(f"{'method':32} {'test RMSE':>15} {'test MAE':>15} {'validation RMSE':>15}")
    for name, result in metrics.items():
        cells = []
        for split, metric in columns:
            cell = f"{result[split][f'{metric}_mean']:.3f}"
            if len(result[split][f"{metric}_per_run"]) > 1:
                cell += f" ± {result[split][f'{metric}_std']:.3f}"
            cells.append(cell)
        print(f"{name:32} {cells[0]:>15} {cells[1]:>15} {cells[2]:>15}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=5, help="LSTM runs per setting (default 5)")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    seeds = list(range(args.seeds))

    train, test = load_train_test()
    actual = pd.concat([train, test])[TARGET]

    runs: dict[str, list[Forecast]] = {PERSISTENCE: [persistence_forecast()]}
    for name, config in LSTM_CONFIGS.items():
        runs[name] = []
        for seed in seeds:
            print(f"training {name}, seed {seed}", flush=True)
            runs[name].append(lstm_forecast(config, seed))

    every_run = [run for method_runs in runs.values() for run in method_runs]
    dates = {
        "validation": shared_dates([run.validation for run in every_run]),
        "test": shared_dates([run.test for run in every_run]),
    }
    metrics = {
        name: {
            split: score(actual, [getattr(run, split) for run in method_runs], split_dates)
            for split, split_dates in dates.items()
        }
        for name, method_runs in runs.items()
    }

    first, last = dates["test"][0].date(), dates["test"][-1].date()
    print(f"\nScored test days: {len(dates['test'])} ({first} to {last}). Errors in °C.")
    print_table(metrics)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "units": "degrees Celsius",
        "seeds": seeds,
        "scored_days": {
            split: {
                "first": str(split_dates[0].date()),
                "last": str(split_dates[-1].date()),
                "count": len(split_dates),
            }
            for split, split_dates in dates.items()
        },
        "metrics": metrics,
        "versions": {
            "python": platform.python_version(),
            "tensorflow": tf.__version__,
            "keras": keras.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    metrics_path = args.results_dir / "metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2) + "\n")

    panels = [
        (
            f"{name}, seed {seeds[0]}: test RMSE "
            f"{metrics[name]['test']['rmse_per_run'][0]:.2f} °C",
            runs[name][0].test[dates["test"]],
            LINE_COLOURS[name],
        )
        for name in LSTM_CONFIGS
    ]
    plot_path = args.results_dir / "test_forecast.png"
    plot_test_forecasts(actual[dates["test"]], panels, plot_path)
    print(f"\nsaved {metrics_path} and {plot_path}")


if __name__ == "__main__":
    main()
