# Code walkthrough

What each module does and why, for anyone reading the source rather than just the
results. REPORT.md covers methodology and findings; this covers implementation.

## `src/fetch_data.py`

Turns NHS England's raw spreadsheet into the tidy CSV every other module reads.

The raw `.xls` has a title/summary/source block occupying the first 13 rows before the
actual data table starts, and a dozen-plus columns covering attendances, admissions, and
4-/12-hour breach counts across three department types — this project only forecasts
one of those (total attendances), so `parse()` picks out just `month`, `attendances` and
`attendances_type1` and renames NHS England's long descriptive column headers to
something shorter to type. It also rounds a handful of early (2010–11) months that come
through as non-integer values — those months were originally collected weekly and
apportioned pro-rata across calendar months by NHS England, which is why they aren't
whole numbers like every later month.

The repo ships with a snapshot already parsed into `data/processed/`, so nothing needs to
be downloaded to run the rest of the pipeline. `download()` exists for refreshing that
snapshot against a newer NHS England release, given that release's direct file URL (which
changes every month, so it's a manual argument rather than a fixed constant).

## `src/dataset.py`

Shared feature engineering and the train/test split, used by every model.

- `load_series()` reads the processed CSV and adds `covid_flag`: 1 for the March 2020 –
  February 2021 window, 0 otherwise. This one flag is what lets SARIMAX (in `models.py`)
  treat the pandemic-era demand collapse as a one-off level shift instead of letting it
  distort the learned seasonal pattern.
- `add_calendar_and_lag_features()` builds the feature set the gradient boosting model
  needs, since — unlike SARIMA or Holt-Winters, which model seasonality and trend
  internally — a generic regressor has no built-in notion of "month" or "trend" and has
  to be handed those explicitly: a cyclical month encoding (`month_sin`/`month_cos`, so
  December and January read as adjacent rather than 11 apart), a plain incrementing time
  index (`t`, for the long-run trend), and three lag-based features (last month's value,
  the same month last year, and a 3-month rolling average).
- `train_test_split_chronological()` splits by time, not at random — the test set is
  strictly the most recent 12 months. A random split would let a model train on data from
  after its test-period forecast origin, which a real forecast never has access to.

## `src/models.py`

The four forecasting approaches, each given the same job: forecast N months starting
right after the training data ends.

- `seasonal_naive()` — no fitting, just repeats each month's value from 12 months
  earlier. The baseline every other model needs to beat to justify its complexity.
- `holt_winters_forecast()` — additive trend + 12-month seasonality via
  `statsmodels.ExponentialSmoothing`. Deliberately left without any COVID-period handling,
  to make the value of SARIMAX's adjustment (below) visible in the results rather than
  assumed.
- `fit_sarima()` — grid-searches a small set of SARIMAX(p,d,q)(P,D,Q,12) orders by AIC and
  returns the best fit. A full auto-ARIMA search wasn't used, to avoid adding a dependency
  beyond statsmodels for what a small manual grid already covers well on a series with one
  dominant seasonal cycle. `covid_flag` is passed in as an exogenous regressor here — this
  is the one model in the project that's told explicitly which months were disrupted.
- `sarima_forecast()` — point forecast plus a 95% prediction interval from the fitted
  SARIMAX model, with the COVID regressor set to zero for all forecast months (both the
  test window and the true future forecast are assumed non-disrupted).
- `fit_gbm()` / `gbm_recursive_forecast()` — a `GradientBoostingRegressor` on the lag
  features from `dataset.py`. The forecast function is recursive by necessity: month 2's
  `lag_1` feature is month 1's *predicted* value, not its true value, because the true
  value doesn't exist yet at forecast time. Using true historical values for those lags
  across the whole forecast horizon would be simpler to code but would let the model see
  the actual future during evaluation — an easier and unrealistic version of the task a
  genuine multi-month-ahead forecast has to solve.

## `src/evaluate.py`

Runs all four models against the 12-month held-out test window and scores them with MAE,
RMSE and MAPE (why three metrics: MAE is the typical error in raw attendance counts, RMSE
penalises large misses more heavily, MAPE expresses the error as a percentage — easier to
compare against operational targets that are themselves percentage-based). Whichever model
has the lowest test MAPE is recorded as `best_model` in `outputs/metrics.json`, which
`forecast.py` and `plots.py` both read — so re-running this against a later NHS England
release and getting a different winner doesn't require touching either of those scripts.

## `src/forecast.py`

The actual deliverable. Reads `best_model` from `outputs/metrics.json`, refits that one
model type on the *entire* history (train and test months both — there's no reason to
withhold the most recent 12 months once the model choice has already been decided), and
forecasts 12 months past the last month NHS England has published.

If the winning model is SARIMA, its native prediction interval is used directly. For any
other winner, there's no built-in interval, so one is approximated instead: the point
forecast is widened by 1.96× the standard deviation of that same model's errors *on the
test window* — a constant-width band, notably less rigorous than SARIMA's (which widens
further out the forecast goes). That gap is one more reason SARIMA was the preferred
choice here, not just its point-forecast accuracy.

## `src/plots.py`

Generates every figure in REPORT.md from the files `evaluate.py` and `forecast.py`
already wrote — this script does no model fitting itself, only reads and draws. Notable
choice: `plot_seasonality()` shows two panels rather than one, because the raw monthly
total makes February look like the year's quietest month largely because February has
fewer days than most other months, not because demand is actually lower — the second
panel divides by each month's day count to strip that calendar artefact out and show the
underlying day-to-day seasonal pattern.
