"""The four forecasting approaches compared in this project.

Simplest to most involved:
  - seasonal_naive: no fitting at all, just repeats last year's pattern.
  - holt_winters: classical exponential smoothing, learns trend + seasonality.
  - fit_sarima / sarima_forecast: SARIMAX, the closest thing to an industry-
    standard operational forecasting model, with a COVID exogenous regressor
    and proper prediction intervals.
  - fit_gbm / gbm_recursive_forecast: a gradient-boosted-tree regressor on
    engineered lag/calendar features, forecast recursively month by month.

All four are given exactly the same job -- forecast N months starting right
after the training data ends -- so their errors on the held-out test set
are directly comparable.
"""
import itertools

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from dataset import TARGET, add_calendar_and_lag_features

SEASONAL_PERIOD = 12


def seasonal_naive(train, steps):
    """Forecast = whatever this same calendar month did a year ago.

    The simplest defensible baseline for a strongly seasonal series like
    A&E attendances -- any more sophisticated model needs to beat this to
    justify its extra complexity.
    """
    last_year = train[TARGET].iloc[-SEASONAL_PERIOD:].to_numpy()
    # Tile the last 12 months so this also works if steps > 12 (not needed
    # here since steps=12, but keeps the function correct in general).
    reps = int(np.ceil(steps / SEASONAL_PERIOD))
    return np.tile(last_year, reps)[:steps]


def holt_winters_forecast(train, steps):
    """Fit additive Holt-Winters (trend + yearly seasonality) and forecast.

    Unlike SARIMAX below, this has no exogenous-regressor mechanism, so it
    has no way to be told "ignore the COVID months when learning the
    seasonal pattern" -- it's included as the classical baseline that
    *doesn't* handle that anomaly specially, to make the SARIMAX COVID
    adjustment's value visible in the results rather than assumed.
    """
    fit = ExponentialSmoothing(
        train[TARGET], trend="add", seasonal="add", seasonal_periods=SEASONAL_PERIOD,
        initialization_method="estimated",
    ).fit()
    forecast = fit.forecast(steps)
    return forecast.to_numpy()


def fit_sarima(train, order_grid=((0, 1, 2), (1,), (0, 1, 2)), seasonal_grid=((0, 1), (1,), (0, 1))):
    """Grid-search a small set of SARIMAX(p,d,q)(P,D,Q,12) orders by AIC.

    A full auto-ARIMA search (e.g. pmdarima) isn't used here to keep the
    project's dependencies to what's already battle-tested (statsmodels);
    a small manual grid over the orders most likely to matter for a
    monthly series with one dominant seasonal cycle covers the same ground
    for this dataset at a fraction of the complexity. `covid_flag` is
    passed in as an exogenous regressor so the model can absorb the 2020-21
    demand collapse as a one-off level shift rather than folding it into
    the learned seasonal pattern.
    """
    exog = train[["covid_flag"]]
    best = None
    for p, d, q in itertools.product(*order_grid):
        for P, D, Q in itertools.product(*seasonal_grid):
            try:
                fit = SARIMAX(
                    train[TARGET], exog=exog, order=(p, d, q),
                    seasonal_order=(P, D, Q, SEASONAL_PERIOD),
                    enforce_stationarity=False, enforce_invertibility=False,
                ).fit(disp=False)
            except Exception:
                # Some order combinations fail to converge or are numerically
                # invalid for this series (e.g. over-differencing) -- skip
                # rather than let one bad combination stop the whole search.
                continue
            if best is None or fit.aic < best.aic:
                best = fit
                best_order = ((p, d, q), (P, D, Q, SEASONAL_PERIOD))
    return best, best_order


def sarima_forecast(fit, steps, covid_future=None):
    """Point forecast + 95% prediction interval from a fitted SARIMAX model.

    `covid_future` lets a forecast span a hypothetical future COVID-like
    period; every forecast actually produced in this project sets it to all
    zeros, since both the test window and the true forward forecast are
    assumed non-disrupted.
    """
    if covid_future is None:
        covid_future = np.zeros(steps)
    exog_future = pd.DataFrame({"covid_flag": covid_future})
    result = fit.get_forecast(steps=steps, exog=exog_future)
    mean = result.predicted_mean.to_numpy()
    ci = result.conf_int(alpha=0.05)
    return mean, ci.iloc[:, 0].to_numpy(), ci.iloc[:, 1].to_numpy()


GBM_FEATURES = ["t", "month_sin", "month_cos", "covid_flag", "lag_1", "lag_12", "roll_mean_3"]


def fit_gbm(train):
    """Fit a gradient-boosted-tree regressor on lag/calendar features.

    Hyperparameters (shallow trees, low learning rate, row subsampling) are
    fixed rather than tuned by cross-validated grid search -- with under
    200 monthly observations there isn't enough data left for a held-out
    tuning split without further shrinking an already-small training set,
    so deliberately conservative defaults were chosen to limit overfitting
    instead. Revisiting this with proper time-series cross-validation is
    noted in the report's Future Work.
    """
    train_feat = add_calendar_and_lag_features(train)
    model = GradientBoostingRegressor(
        n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=42,
    )
    model.fit(train_feat[GBM_FEATURES], train_feat[TARGET])
    return model, train_feat


def gbm_recursive_forecast(model, history, steps):
    """Forecast `steps` months ahead, feeding each prediction back in as the
    next step's lag feature.

    This has to be recursive rather than computed in one batch: lag_1 and
    lag_12 for month 2 of the forecast depend on month 1's value, which
    doesn't exist yet at forecast time. Using the *true* historical values
    for those lags across the whole forecast horizon (simpler to code, but
    wrong) would let the model see the actual future during evaluation --
    a much easier task than the genuine multi-month-ahead forecast this
    project is evaluating, and not something available at forecast time in
    real operational use.

    `history` must be the raw (non-feature-engineered) train DataFrame,
    with at least the last 12 months of true attendances to seed lag_12.
    """
    values = history[TARGET].tolist()
    months = list(history["month"])
    t_next = len(add_calendar_and_lag_features(history))  # continues the trend index used at fit time

    forecasts = []
    for _ in range(steps):
        next_month = months[-1] + pd.DateOffset(months=1)
        month_num = next_month.month
        row = {
            "t": t_next,
            "month_sin": np.sin(2 * np.pi * month_num / 12),
            "month_cos": np.cos(2 * np.pi * month_num / 12),
            "covid_flag": 0,  # both the test window and the forward forecast are treated as non-disrupted
            "lag_1": values[-1],
            "lag_12": values[-12],
            "roll_mean_3": np.mean(values[-3:]),
        }
        X_next = pd.DataFrame([row])[GBM_FEATURES]
        pred = model.predict(X_next)[0]

        forecasts.append(pred)
        values.append(pred)
        months.append(next_month)
        t_next += 1

    return np.array(forecasts)
