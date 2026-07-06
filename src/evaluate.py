"""Run all four models on the held-out test window and score them.

This is the one script that actually decides which model "wins" -- its
output (outputs/metrics.json) is what forecast.py reads to pick which model
to refit on the full history, and what plots.py reads to draw the
test-period comparison chart.
"""
import json
import os

import numpy as np

from dataset import TARGET, load_series, train_test_split_chronological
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


def score(actual, predicted):
    """MAE, RMSE and MAPE for one model's forecast against the true test values.

    All three are reported rather than just one because they answer
    slightly different questions: MAE is the typical error in raw
    attendances, RMSE weights big misses more heavily (relevant if a model
    is fine most months but badly wrong in one), and MAPE expresses the
    error as a percentage, which is easier to judge against the 4-hour
    performance target's own percentage terms.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    errors = predicted - actual
    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))
    mape = np.mean(np.abs(errors / actual)) * 100
    return {"mae": mae, "rmse": rmse, "mape": mape}


def main():
    df = load_series()
    train, test = train_test_split_chronological(df)
    steps = len(test)
    actual = test[TARGET].to_numpy()

    results = {}

    sn_forecast = seasonal_naive(train, steps)
    results["seasonal_naive"] = {"forecast": sn_forecast.tolist(), **score(actual, sn_forecast)}

    hw_forecast = holt_winters_forecast(train, steps)
    results["holt_winters"] = {"forecast": hw_forecast.tolist(), **score(actual, hw_forecast)}

    sarima_fit, sarima_order = fit_sarima(train)
    sarima_mean, sarima_lo, sarima_hi = sarima_forecast(sarima_fit, steps)
    results["sarima"] = {
        "forecast": sarima_mean.tolist(), "ci_lower": sarima_lo.tolist(), "ci_upper": sarima_hi.tolist(),
        "order": sarima_order, **score(actual, sarima_mean),
    }

    gbm_model, _ = fit_gbm(train)
    gbm_forecast = gbm_recursive_forecast(gbm_model, train, steps)
    results["gbm"] = {"forecast": gbm_forecast.tolist(), **score(actual, gbm_forecast)}

    # Picking the model with the lowest test MAPE, rather than hardcoding a
    # winner up front, is what lets forecast.py stay correct if this project
    # is re-run against a later NHS England release and the ranking changes.
    best_model = min(results, key=lambda name: results[name]["mape"])

    output = {
        "test_months": test["month"].dt.strftime("%Y-%m-%d").tolist(),
        "actual": actual.tolist(),
        "models": results,
        "best_model": best_model,
    }
    os.makedirs(os.path.dirname(METRICS_PATH), exist_ok=True)
    with open(METRICS_PATH, "w") as f:
        json.dump(output, f, indent=2)

    print(f"{'model':<16}{'MAE':>12}{'RMSE':>12}{'MAPE %':>10}")
    for name, r in results.items():
        print(f"{name:<16}{r['mae']:>12,.0f}{r['rmse']:>12,.0f}{r['mape']:>10.2f}")
    print(f"\nBest model on test MAPE: {best_model}")


if __name__ == "__main__":
    main()
