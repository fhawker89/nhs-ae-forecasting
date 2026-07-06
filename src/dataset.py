"""Load the processed A&E series and turn it into model-ready features.

Everything downstream (baselines, SARIMA, the gradient-boosting model,
plotting) starts from `load_series()`, so date handling, the COVID flag,
and the train/test cut only need to be defined once, here.
"""
import os

import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_PATH = os.path.join(ROOT_DIR, "data", "processed", "ae_attendances_monthly.csv")

# The target series this project forecasts: total monthly A&E attendances
# across all department types (Type 1/2/3), England-wide. attendances_type1
# (major A&E only) is kept in the data for reference/discussion but isn't
# forecast separately -- one well-evaluated target beats two shallow ones.
TARGET = "attendances"

# England went into national lockdown on 23 March 2020, and attendances did
# not return to a normal, non-suppressed level until the second lockdown
# fully lifted -- the raw numbers (see README/REPORT) show a sharp trough
# in April 2020 and a second, smaller dip in Jan/Feb 2021. Flagging this
# whole stretch lets SARIMAX absorb it as a one-off level shift via an
# exogenous regressor, rather than letting a 20+ month demand collapse
# distort the estimated seasonal pattern used to forecast ordinary years.
COVID_START = "2020-03-01"
COVID_END = "2021-02-01"

# How many months to hold back as a test set. A full 12 months is used
# (rather than e.g. 3 or 6) so evaluation covers a complete seasonal cycle,
# including the winter peak that operational forecasts care about most.
TEST_MONTHS = 12


def load_series():
    """Return the monthly series as a DataFrame indexed by month, sorted ascending."""
    df = pd.read_csv(PROCESSED_PATH, parse_dates=["month"])
    df = df.sort_values("month").reset_index(drop=True)
    df["covid_flag"] = df["month"].between(COVID_START, COVID_END).astype(int)
    return df


def add_calendar_and_lag_features(df):
    """Add the features the gradient-boosting model uses.

    SARIMA and Holt-Winters model seasonality and trend internally, but a
    generic regressor like gradient boosting has no built-in notion of
    "month" or "time" -- it only sees whatever columns we hand it, so those
    have to be engineered explicitly:
      - month_sin/month_cos: encode month-of-year on a circle (rather than
        as a raw 1-12 integer) so the model can see that December and
        January are adjacent, not 11 units apart.
      - t: a plain incrementing time index, giving the model a way to learn
        the long-run upward trend in attendances.
      - lag_1 / lag_12: last month's and last year's same-month value --
        the two most informative recent-history signals for this series.
      - roll_mean_3: a 3-month rolling average, smoothing out one-off noisy
        months so the model isn't overly swayed by a single unusual value.
    """
    out = df.copy()
    out["t"] = np.arange(len(out))
    month_num = out["month"].dt.month
    out["month_sin"] = np.sin(2 * np.pi * month_num / 12)
    out["month_cos"] = np.cos(2 * np.pi * month_num / 12)
    out["lag_1"] = out[TARGET].shift(1)
    out["lag_12"] = out[TARGET].shift(12)
    out["roll_mean_3"] = out[TARGET].shift(1).rolling(window=3).mean()
    # The lag/rolling features above are undefined for the first 12 rows
    # (no year-ago value exists yet) -- drop those rather than feeding the
    # model NaNs, since there's plenty of history left without them.
    out = out.dropna().reset_index(drop=True)
    return out


def train_test_split_chronological(df, test_months=TEST_MONTHS):
    """Split into train/test by time, not at random.

    Shuffling months before splitting (the usual random train/test split)
    would let the model train on data from *after* the test period, which
    isn't a situation a real forecast is ever in -- so the split has to
    preserve chronological order, with the test set strictly the most
    recent `test_months` rows.
    """
    train = df.iloc[:-test_months].reset_index(drop=True)
    test = df.iloc[-test_months:].reset_index(drop=True)
    return train, test
