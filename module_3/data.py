"""Load the real glucose readings (UCI / AIM-94 diabetes dataset) as daily averages."""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parents[1] / "data" / "diabetes"
GLUCOSE_CODES = [48, 57, 58, 59, 60, 61, 62, 63, 64]  # the other codes are insulin, meals, etc.


def read_file(path):
    """Returns the valid glucose readings in one file."""
    rows = pd.read_csv(path, sep="\t", names=["date", "time", "code", "value"],
                       dtype=str, encoding="latin1")
    # Broken entries (such as "0Hi" or June 31) become missing and are removed
    rows["date"] = pd.to_datetime(rows["date"], format="%m-%d-%Y", errors="coerce")
    rows["code"] = pd.to_numeric(rows["code"], errors="coerce")
    rows["value"] = pd.to_numeric(rows["value"], errors="coerce")
    rows = rows.dropna()
    return rows[rows["code"].isin(GLUCOSE_CODES) & (rows["value"] > 0)]


def load_patients():
    """Returns {name: daily average glucose}. Days without readings are NaN.

    Many neighbouring files overlap with identical readings, so they are the same person.
    Files of one person are in date order, so a new person starts when the date goes back.
    Joining them keeps the same person out of both the training and the test data.
    """
    groups = []
    previous_start = None
    for path in sorted(DATA.glob("data-[0-9][0-9]")):
        rows = read_file(path)
        start = rows["date"].min()
        if previous_start is None or start <= previous_start:
            groups.append([])
        groups[-1].append((path.name[-2:], rows))
        previous_start = start

    patients = {}
    for group in groups:
        first, last = group[0][0], group[-1][0]
        name = f"File {first}" if first == last else f"Files {first}-{last}"
        rows = pd.concat([rows for _, rows in group]).drop_duplicates()
        patients[name] = rows.groupby("date")["value"].mean().asfreq("D")
    return patients


def split_patients(patients):
    """Split by person: about 60% training, 20% validation and 20% test."""
    names = np.random.default_rng(42).permutation(list(patients))
    a, b = int(len(names) * 0.6), int(len(names) * 0.8)
    return [{str(n): patients[n] for n in part} for part in (names[:a], names[a:b], names[b:])]


def complete_windows(series, length):
    """Returns every stretch of `length` days in a row without a missing day."""
    values = series.to_numpy()
    windows = [values[i:i + length] for i in range(len(values) - length + 1)]
    return [w for w in windows if not np.isnan(w).any()]


def longest_run(series):
    """Returns the longest part of the series without a missing day."""
    run_number = series.isna().cumsum()
    best = run_number[series.notna()].value_counts().idxmax()
    return series[(run_number == best) & series.notna()]
