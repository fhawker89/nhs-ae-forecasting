"""Produce the actual operational deliverable: a 12-month-ahead forecast.

evaluate.py answers "which model works best" using a held-out test window.
This script takes whichever model won that comparison, refits it on the
*entire* history (including the months held out for testing -- no reason to
throw that data away once the model choice is made), and forecasts forward
past the last month NHS England has published, which is the actual thing an
operations team would want for staffing/capacity planning.
"""
import json
import os

import numpy as np
import pandas as pd

from dataset import TARGET, load_series
from models import (
    fit_gbm,
    fit_sarima,
    gbm_recursive_forecast,
    holt_winters_forecast,
    sarima_forecast,
    seasonal_naive,
)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS_PATH = os.path.join(ROOT_DIR, "outputs", "metrics.json")
FORECAST_PATH = os.path.join(ROOT_DIR, "outputs", "forecast_next_12_months.csv")
HORIZON = 12


def forecast_with(model_name, full_history, steps):
    """Refit `model_name` on the full history and forecast `steps` ahead."""
    if model_name == "seasonal_naive":
        return seasonal_naive(full_history, steps)
    if model_name == "holt_winters":
        return holt_winters_forecast(full_history, steps)
    if model_name == "sarima":
        fit, _ = fit_sarima(full_history)
        mean, lo, hi = sarima_forecast(fit, steps)
        return mean, lo, hi
    if model_name == "gbm":
        model, _ = fit_gbm(full_history)
        return gbm_recursive_forecast(model, full_history, steps)
    raise ValueError(f"unknown model: {model_name}")


def main():
    with open(METRICS_PATH) as f:
        metrics = json.load(f)
    best_model = metrics["best_model"]

    full_history = load_series()
    result = forecast_with(best_model, full_history, HORIZON)

    if best_model == "sarima":
        mean, lo, hi = result
    else:
        # SARIMAX gives a proper prediction interval derived from its
        # estimated forecast-error variance; the other models don't produce
        # one natively. As an approximation, this widens the point forecast
        # by 1.96x the standard deviation of that same model's *test-period*
        # errors (a constant-width band, rather than one that widens with
        # horizon the way SARIMA's does) -- serviceable for a rough
        # planning range, but explicitly a less rigorous interval than
        # SARIMA's, which is one more reason SARIMA was the preferred model
        # here rather than only going on its point-forecast accuracy.
        mean = result
        test_forecast = np.array(metrics["models"][best_model]["forecast"])
        test_actual = np.array(metrics["actual"])
        residual_std = np.std(test_forecast - test_actual)
        lo = mean - 1.96 * residual_std
        hi = mean + 1.96 * residual_std

    last_month = full_history["month"].iloc[-1]
    future_months = pd.date_range(last_month + pd.DateOffset(months=1), periods=HORIZON, freq="MS")

    out = pd.DataFrame({
        "month": future_months.strftime("%Y-%m-%d"),
        "forecast": np.round(mean).astype(int),
        "ci_lower": np.round(lo).astype(int),
        "ci_upper": np.round(hi).astype(int),
    })
    out.to_csv(FORECAST_PATH, index=False)
    print(f"Forecast model: {best_model}")
    print(out.to_string(index=False))
    print(f"\nSaved to {FORECAST_PATH}")


if __name__ == "__main__":
    main()
