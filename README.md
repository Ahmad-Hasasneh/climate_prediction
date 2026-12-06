# Next-day temperature forecasting with an LSTM

Predicting tomorrow's mean temperature in Delhi from the previous days' weather,
and checking whether an LSTM does better than the simplest possible forecast.

**Origin and credit.** This is a university team project from 2024. The original
repository was published by teammate Rakan:
[rakanhamdan/climate_prediction](https://github.com/rakanhamdan/climate_prediction).
The notebook, the model and the analysis in it are the team's work. In 2026
Ahmad Hasasneh, a member of that team, restructured the code and re-evaluated
the model. The 2024 notebook is kept unchanged in
[`notebooks/original_2024/`](notebooks/original_2024/Time_Series.ipynb).

**What changed in 2026 compared with the 2024 original**

- The single Colab notebook became a small Python package with one command that
  trains, evaluates and saves the results.
- A naive baseline was added (tomorrow = today). The 2024 work reported an LSTM
  error with nothing to compare it to.
- Random seeds are fixed and every LSTM setting is trained 5 times, so results
  are reported as mean ± standard deviation instead of one unseeded run.
- The 2024 pipeline is reproduced with its original settings, next to a revised
  configuration chosen on the validation split only.
- A duplicated date in the data is handled (see [Data](#data)).
- Unit tests, pinned dependencies and this README were added. The earlier
  README said the project predicts "the next few months"; the model makes
  one-day-ahead predictions, and this README says so.

## Problem

Given the last few days of daily weather readings (mean temperature, humidity,
wind speed), predict the next day's mean temperature. Errors are reported in
degrees Celsius as RMSE and MAE.

Each prediction uses the true readings of the preceding days. The model is not
asked to forecast weeks or months ahead from a single starting point.

## Data

Two CSV files in [`data/`](data/), daily values with the columns `date`,
`meantemp`, `humidity`, `wind_speed`, `meanpressure`:

| File | Rows | Dates |
| --- | --- | --- |
| `DailyClimateTrain.csv` | 1,462 | 2013-01-01 to 2017-01-01 |
| `DailyClimateTest.csv` | 114 | 2017-01-01 to 2017-04-24 |

The files come from the public Kaggle dataset
[Daily Climate time series data](https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data)
(Delhi, India; licence CC0: Public Domain). The 2024 repository did not record this; it was
checked in December 2026: both files are byte for byte identical to the Kaggle files
`DailyDelhiClimateTrain.csv` and `DailyDelhiClimateTest.csv`, only renamed.

Two things to know about the data:

- `meanpressure` contains impossible readings (from -3 to 7,679 hPa). The 2024
  team left the column out, and so does this code.
- The training file ends with a row dated 2017-01-01, which is also the first
  date of the test file, with different values (10.0 °C against 15.9 °C). The
  2026 settings drop that training row.

## Method

- **Split.** The first 80% of the training file trains the model. The last 20%
  is the validation set, used for early stopping and for choosing settings. The
  test file is only used for the final scores.
- **Scaling.** Fitted on the training part only: min-max for temperature and
  humidity, median and interquartile range for wind speed (it has outliers).
- **Windows.** Each input is the block of days just before the target day.
- **Model.** One LSTM layer and a linear output, trained with Adam on mean
  squared error (TensorFlow/Keras, the library the 2024 notebook used).

Three methods are compared:

| | Persistence | LSTM, 2024 notebook settings | LSTM, 2026 settings |
| --- | --- | --- | --- |
| Input window | 1 day | 3 days | 7 days |
| Extra inputs | none | none | day of year (sine, cosine) |
| LSTM units | n/a | 100 | 16 |
| Predicts | n/a | tomorrow's temperature | change from today to tomorrow |
| Batch size, epoch limit, patience | n/a | 1, 30, 10 | 32, 200, 20 |

The 2026 settings were picked by validation RMSE from a small search over the
window length (3 to 30 days), the LSTM size (16 to 64 units), predicting the
level or the change, and adding the day-of-year inputs, with 3 seeds per
setting. Not every combination was run. Test data played no part in that
choice, and the test scores below come from the first run with the final
settings. The search script itself is not part of this repository.

## Results

Test scores on the 111 days from 2017-01-04 to 2017-04-24, the same days the
2024 notebook scored. Every method is scored on exactly these days. LSTM rows
are the mean ± sample standard deviation over 5 seeds (0 to 4). The validation
column covers 289 days, 2016-03-18 to 2016-12-31.

| Method | Test RMSE (°C) | Test MAE (°C) | Validation RMSE (°C) |
| --- | --- | --- | --- |
| Persistence (tomorrow = today) | 1.682 | 1.306 | 1.661 |
| LSTM, 2024 notebook settings | 1.735 ± 0.088 | 1.339 ± 0.087 | 1.674 ± 0.065 |
| LSTM, 2026 settings | 1.641 ± 0.016 | 1.328 ± 0.013 | 1.578 ± 0.009 |

What these numbers say:

- The 2024 notebook reported a test RMSE of 1.82 °C from one unseeded run. Rerun
  here with 5 seeds, the same settings give 1.66 to 1.88 °C. On average that is
  slightly worse than persistence, which needs no model at all.
- The 2026 settings are a little better than persistence on RMSE (about 2%, and
  in all 5 runs) and a little worse on MAE (also in all 5 runs). They are much
  more stable from seed to seed than the 2024 settings.
- The honest summary: on this data an LSTM gives no clear gain over "tomorrow =
  today" for one-day-ahead temperature. The gain on the validation split (about
  5%) shrank on the test file.

![Predicted and actual daily mean temperature over the test period](results/test_forecast.png)

Both models mostly follow the previous day's value, which is why their curves
look like the actual curve shifted by one day.

The full numbers, including every seed, are in
[`results/metrics.json`](results/metrics.json).

## What the review of the 2024 notebook found

Already sound in the original:

- The scalers were fitted on the training split only and then applied to the
  validation and test data.
- The validation split was chronological, and the test file was not used for
  training.
- The reported RMSE was converted back to degrees Celsius.

Weaknesses, and what was done about each:

| Weakness in 2024 | 2026 |
| --- | --- |
| No baseline, so there was no way to tell whether 1.82 °C was good | Persistence baseline scored on the same days |
| No random seed and a single run; the result moves by about 0.2 °C between runs | Fixed seeds, 5 runs, mean ± standard deviation |
| README described forecasting "the next few months" | Task described as what it is: one day ahead |
| Training row with the same date as the first test row | Row dropped in the 2026 settings |
| Large model for the data (41,701 weights for about 1,170 training samples) updated one sample at a time | 16 units (1,425 weights), batches of 32 |
| Ran only on Google Colab (`/content/...` paths), unused imports, warnings switched off | Package with relative data paths, pinned requirements, tests |

## How to run

Tested with Python 3.11 on macOS (Apple Silicon), CPU only.

```bash
git clone https://github.com/Ahmad-Hasasneh/climate_prediction.git
cd climate_prediction
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m climate.train     # trains everything, prints the table, writes results/
python -m pytest            # runs the tests
```

`python -m climate.train` took about two minutes on the laptop it was tested
on (Apple M4 Max, CPU). It trains
10 small models (2 settings × 5 seeds) and rewrites `results/metrics.json` and
`results/test_forecast.png`. Two consecutive runs on the same machine produced
identical files. Other hardware or library versions may differ slightly.

## Project layout

```
climate/
  data.py            load the CSV files
  preprocessing.py   scaling, day-of-year inputs, sliding windows
  model.py           the LSTM
  forecast.py        settings, persistence baseline, LSTM training and prediction
  metrics.py         RMSE and MAE
  plots.py           test-period plot
  train.py           entry point: python -m climate.train
tests/               unit tests (windowing, scaling, metrics, forecasts)
data/                the two CSV files
results/             metrics.json and test_forecast.png from the last run
notebooks/original_2024/Time_Series.ipynb   the team's 2024 notebook, unchanged
```

## Limits

- The test file covers 111 scored days in one season (January to April 2017).
  Differences of a few hundredths of a degree between methods are small against
  that sample size, and no significance test was run.
- Only one-day-ahead forecasts are evaluated. Nothing here shows how the model
  would do several days or months ahead.
- The validation split was used both for early stopping and for choosing the
  2026 settings, so validation scores are optimistic. The test scores are the
  ones to read.
- The model is trained on data up to March 2016 and validated on the rest of
  2016. It is not retrained on the validation period before testing.
- One city and four years of data. The results say nothing about other
  locations.
- The 2024 settings are reproduced with a newer TensorFlow release than the
  team used, so the reproduced numbers are not the notebook's exact run.
