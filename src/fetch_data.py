"""Turn NHS England's raw "Monthly A&E Time Series" spreadsheet into a tidy CSV.

NHS England publishes this file every month with a few header/notes rows
above the actual table, a mix of admissions and attendance columns we don't
need, and a version number baked into the filename. This script strips all
of that down to the two columns this project actually forecasts, so every
other module can just do `pd.read_csv(...)` without caring about any of the
spreadsheet's formatting quirks.
"""
import argparse
import os

import pandas as pd
import requests

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(ROOT_DIR, "data", "raw", "monthly_ae_time_series.xls")
PROCESSED_PATH = os.path.join(ROOT_DIR, "data", "processed", "ae_attendances_monthly.csv")

# NHS England re-publish this file monthly under a new URL (the month name
# and a random suffix both change), so this link will go stale -- it's kept
# here for reference/re-downloading, not as something the pipeline depends
# on working forever. The committed copy in data/raw/ is what everything
# else in this project actually reads.
SOURCE_URL = "https://www.england.nhs.uk/statistics/statistical-work-areas/ae-waiting-times-and-activity/"

# In the "Activity" sheet, rows 0-13 are a title/summary/source block NHS
# England prepends to every one of these releases -- row 13 (0-indexed) is
# the real column header, so the data table starts at row 14.
HEADER_ROW = 13


def download(url=SOURCE_URL, dest=RAW_PATH):
    """Fetch the latest raw spreadsheet from NHS England.

    Not run by default -- the repo ships with a snapshot already in
    data/raw/ so the project works offline and reproducibly. Only useful if
    you want to pull in months published after this snapshot was taken.
    `url` needs to be the *direct* .xls link from NHS England's A&E waiting
    times page (it changes every release), not the page itself.
    """
    response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    response.raise_for_status()
    with open(dest, "wb") as f:
        f.write(response.content)


def parse(raw_path=RAW_PATH):
    """Read the 'Activity' sheet and return a tidy monthly DataFrame.

    Keeps just `month` and `attendances` (all-department total) plus
    `attendances_type1` (major A&E departments only), since those are the
    two series this project models -- the admissions and 4-/12-hour breach
    columns in the same sheet belong to a different question than the one
    this project answers.
    """
    raw = pd.read_excel(raw_path, sheet_name="Activity", header=HEADER_ROW)
    # NHS England names these columns with full descriptive titles that are
    # awkward to type repeatedly -- rename to short, code-friendly names.
    raw = raw.rename(
        columns={
            "Period": "month",
            "Total Attendances": "attendances",
            "Type 1 Departments - Major A&E": "attendances_type1",
        }
    )
    df = raw[["month", "attendances", "attendances_type1"]].copy()
    # Rows after the last real data row are blank (NaN) padding left over
    # from the spreadsheet's fixed row count -- drop them rather than
    # forecasting on empty months.
    df = df.dropna(subset=["month", "attendances"])
    df["month"] = pd.to_datetime(df["month"])
    # A handful of early months (2010-11) were originally collected weekly
    # and apportioned pro-rata across calendar months by NHS England, which
    # is why they show up as non-integer attendance counts -- round here so
    # every month is on the same (whole-attendance) footing as the rest of
    # the series, rather than mixing exact counts with estimates.
    df["attendances"] = df["attendances"].round().astype(int)
    df["attendances_type1"] = df["attendances_type1"].round().astype(int)
    df = df.sort_values("month").reset_index(drop=True)
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download", metavar="URL", default=None,
        help="re-download the raw .xls from this direct NHS England URL before parsing",
    )
    args = parser.parse_args()

    if args.download:
        download(url=args.download)

    df = parse()
    os.makedirs(os.path.dirname(PROCESSED_PATH), exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)
    print(f"Wrote {len(df)} months ({df['month'].min().date()} to {df['month'].max().date()}) to {PROCESSED_PATH}")


if __name__ == "__main__":
    main()
