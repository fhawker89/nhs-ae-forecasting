"""Generate every figure used in REPORT.md from the saved metrics/forecast files.

Run after evaluate.py and forecast.py (both of which have to have already
written outputs/metrics.json and outputs/forecast_next_12_months.csv) --
this script does no model fitting itself, it only reads what those two
already produced plus the raw series, and draws pictures of it.
"""
import calendar
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dataset import COVID_END, COVID_START, TARGET, load_series

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_DIR = os.path.join(ROOT_DIR, "outputs", "figures")
METRICS_PATH = os.path.join(ROOT_DIR, "outputs", "metrics.json")
FORECAST_PATH = os.path.join(ROOT_DIR, "outputs", "forecast_next_12_months.csv")

MODEL_LABELS = {
    "seasonal_naive": "Seasonal naive",
    "holt_winters": "Holt-Winters",
    "sarima": "SARIMA",
    "gbm": "Gradient boosting",
}


def plot_full_series(df, out_path):
    """The whole history in one chart: the long-run upward trend, the
    winter-peaked seasonal wobble on top of it, and -- shaded -- the
    COVID-disrupted stretch that later modelling has to treat specially
    rather than average into the ordinary seasonal pattern."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(df["month"], df[TARGET] / 1000, color="tab:blue", linewidth=1.2)
    ax.axvspan(pd.Timestamp(COVID_START), pd.Timestamp(COVID_END), color="grey", alpha=0.25, label="COVID-disrupted period")
    ax.set_xlabel("Month")
    ax.set_ylabel("Attendances (thousands)")
    ax.set_title("Monthly A&E attendances, England, Aug 2010 - present")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_seasonality(df, out_path):
    """Attendances by calendar month, using only the non-COVID-flagged
    months (including 2020-21 would make an otherwise-clean seasonal
    pattern look far noisier than it actually is in an ordinary year).

    Two panels, because the raw monthly total is a slightly misleading
    picture of "seasonal demand" on its own: February's total looks like
    the year's low point, but February also has 2-3 fewer days than most
    other months, so part of that dip is simply fewer days to accumulate
    attendances on, not lower demand. Dividing by each month's actual day
    count (right panel) removes that calendar artefact and shows what's
    really a summer peak / new year trough in day-to-day demand -- a
    materially different, and more useful, read for staffing purposes than
    the left panel alone would give.
    """
    normal = df[df["covid_flag"] == 0].copy()
    normal["month_num"] = normal["month"].dt.month
    days_in_month = normal.apply(lambda r: calendar.monthrange(r["month"].year, r["month_num"])[1], axis=1)
    normal["per_day"] = normal[TARGET] / days_in_month

    month_labels = [pd.Timestamp(2000, m, 1).strftime("%b") for m in range(1, 13)]
    by_month_total = [normal.loc[normal["month_num"] == m, TARGET] / 1000 for m in range(1, 13)]
    by_month_per_day = [normal.loc[normal["month_num"] == m, "per_day"] / 1000 for m in range(1, 13)]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].boxplot(by_month_total, tick_labels=month_labels)
    axes[0].set_ylabel("Attendances (thousands)")
    axes[0].set_title("Total attendances per month")

    axes[1].boxplot(by_month_per_day, tick_labels=month_labels)
    axes[1].set_ylabel("Attendances per day (thousands)")
    axes[1].set_title("Attendances per day in month\n(adjusts for month length)")

    fig.suptitle("Seasonal pattern by calendar month (non-COVID-affected years)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_test_forecast_comparison(metrics, out_path):
    """Actual vs. each model's forecast over the 12-month test window --
    the chart version of the MAE/RMSE/MAPE table, showing *where* each
    model's error comes from rather than just how big it is on average."""
    months = pd.to_datetime(metrics["test_months"])
    actual = np.array(metrics["actual"]) / 1000

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(months, actual, color="black", linewidth=2, marker="o", label="Actual")
    for name, r in metrics["models"].items():
        forecast = np.array(r["forecast"]) / 1000
        ax.plot(months, forecast, linestyle="--", marker=".", label=MODEL_LABELS[name])

    ax.set_xlabel("Month")
    ax.set_ylabel("Attendances (thousands)")
    ax.set_title("Test-period forecast vs. actual, by model")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_error_comparison(metrics, out_path):
    """Grouped bar chart of MAE/RMSE/MAPE per model -- the same numbers as
    the results table, in a form that makes the size of SARIMA's advantage
    over the other three easier to judge at a glance than reading digits."""
    names = list(metrics["models"].keys())
    labels = [MODEL_LABELS[n] for n in names]
    mae = [metrics["models"][n]["mae"] / 1000 for n in names]
    rmse = [metrics["models"][n]["rmse"] / 1000 for n in names]

    x = np.arange(len(names))
    width = 0.35
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.bar(x - width / 2, mae, width, label="MAE (thousands)", color="tab:blue")
    ax1.bar(x + width / 2, rmse, width, label="RMSE (thousands)", color="tab:orange")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Attendances (thousands)")
    ax1.set_ylim(0, max(rmse) * 1.3)
    fig.suptitle("Test-period forecast error by model", y=1.0)
    # Legend placed as a horizontal strip between the title and the axes,
    # rather than inside a corner, so it can't overlap either the tallest
    # bars or the MAPE annotations above them.
    ax1.legend(loc="lower left", bbox_to_anchor=(0, 1.01, 1, 0.15), ncol=2, mode="expand")

    # MAPE is on a genuinely different scale (a percentage rather than an
    # attendance count), so it's plotted as annotated text above each group
    # rather than crammed onto the same y-axis as MAE/RMSE.
    mape = [metrics["models"][n]["mape"] for n in names]
    for xi, m in zip(x, mape):
        ax1.annotate(f"MAPE {m:.1f}%", (xi, max(mae[xi], rmse[xi]) + 2), ha="center", fontsize=9, color="dimgrey")

    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_forecast(df, forecast_df, best_model, out_path):
    """The actual deliverable: recent history plus the 12-month-ahead
    forecast and its uncertainty band, which is what an operations team
    reading this report would actually act on."""
    recent = df[df["month"] >= df["month"].max() - pd.DateOffset(months=24)]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(recent["month"], recent[TARGET] / 1000, color="black", label="Actual")
    ax.plot(forecast_df["month"], forecast_df["forecast"] / 1000, color="tab:red", linestyle="--", marker=".", label=f"Forecast ({MODEL_LABELS[best_model]})")
    ax.fill_between(
        forecast_df["month"], forecast_df["ci_lower"] / 1000, forecast_df["ci_upper"] / 1000,
        color="tab:red", alpha=0.15, label="95% interval",
    )
    ax.set_xlabel("Month")
    ax.set_ylabel("Attendances (thousands)")
    ax.set_title("12-month-ahead forecast of monthly A&E attendances")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    df = load_series()

    with open(METRICS_PATH) as f:
        metrics = json.load(f)
    forecast_df = pd.read_csv(FORECAST_PATH, parse_dates=["month"])

    plot_full_series(df, os.path.join(FIGURES_DIR, "ae_full_time_series.png"))
    plot_seasonality(df, os.path.join(FIGURES_DIR, "ae_seasonality.png"))
    plot_test_forecast_comparison(metrics, os.path.join(FIGURES_DIR, "ae_test_forecast_comparison.png"))
    plot_error_comparison(metrics, os.path.join(FIGURES_DIR, "ae_model_error_comparison.png"))
    plot_forecast(df, forecast_df, metrics["best_model"], os.path.join(FIGURES_DIR, "ae_forecast_next_12_months.png"))


if __name__ == "__main__":
    main()
