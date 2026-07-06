# NHS A&E Attendance Forecasting

A monthly operational forecasting pipeline for NHS A&E attendances in England: four
forecasting approaches (seasonal naive, Holt-Winters, SARIMA, gradient boosting) are
fitted on a held-out test window, compared on forecast accuracy, and the best one is
used to produce a 12-month-ahead forecast with a prediction interval.

## Objective

Give an operations/capacity-planning team a defensible forecast of total monthly A&E
attendances for the next 12 months, with an honest sense of how much to trust it — not
just a single number, but a comparison of methods and an uncertainty band around the
final forecast.

## Dataset

[NHS England: A&E Attendances and Emergency Admissions](https://www.england.nhs.uk/statistics/statistical-work-areas/ae-waiting-times-and-activity/) —
the official monthly time series of total A&E attendances across all NHS and independent
sector providers in England, August 2010 to present (190 months at the time this was
built). A snapshot of the raw spreadsheet is committed in `data/raw/`; `src/fetch_data.py`
turns it into the tidy CSV everything else reads.

## Method

- **Target**: total monthly A&E attendances (all department types), England-wide.
- **Split**: chronological — the last 12 months are held out as a test set, everything
  before that is training data. No random shuffling, since a real forecast never has
  access to data from after the point it's made.
- **Models compared**: seasonal naive baseline, Holt-Winters exponential smoothing,
  SARIMAX (with a COVID-period exogenous regressor), and gradient boosting on
  lag/calendar features (forecast recursively, not one-step-ahead).
- **Evaluation**: MAE, RMSE and MAPE on the 12-month test window.
- **Forecast**: the best-performing model is refit on the full history and used to
  forecast the next 12 months, with a 95% prediction interval.

## Setup

```bash
pip install -r requirements.txt
```

The processed CSV is already committed, so no download step is required to run the
pipeline. To refresh it from the currently-published NHS England spreadsheet instead:

```bash
cd src
python fetch_data.py --download <direct .xls URL from the NHS England A&E statistics page>
```

## Usage

```bash
cd src
python evaluate.py   # fits all 4 models on the held-out test window, prints + saves comparison
python forecast.py   # refits the best model on the full history, forecasts 12 months ahead
python plots.py       # generates all report figures into outputs/figures/
```

## Results

See [REPORT.md](REPORT.md) for full methodology, results, and discussion.
See [CODE.md](CODE.md) for a walkthrough of how each module works.

## Repo structure

```
src/
  fetch_data.py   # parses NHS England's raw spreadsheet into a tidy CSV
  dataset.py      # loads the series, engineers features, chronological train/test split
  models.py       # the four forecasting approaches
  evaluate.py     # scores all four on the test window, picks the best by MAPE
  forecast.py     # refits the best model on full history, forecasts 12 months ahead
  plots.py        # generates every figure used in REPORT.md
outputs/
  figures/                        # report figures
  metrics.json                    # test-window forecasts + error metrics for all 4 models
  forecast_next_12_months.csv     # the actual forward forecast + interval
data/
  raw/           # NHS England's original spreadsheet
  processed/     # cleaned monthly CSV
```

## Limitations

This forecasts one national aggregate series. A real capacity-planning deployment would
need trust-level or department-level forecasts (staffing decisions are made locally, not
nationally), and would need to re-validate the COVID adjustment and model choice against
newly published months on a rolling basis rather than as a one-off comparison. See
REPORT.md's Limitations and Future Work sections for more detail.
