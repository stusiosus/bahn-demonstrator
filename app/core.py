"""Data loading and the estimate itself. No Streamlit layout code here."""

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed" / "app"
QUANTILE_NAMES = ["q10", "q25", "q50", "q75", "q90"]
QUANTILE_LEVELS = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
THRESHOLDS = (5, 10, 15, 30)
MIN_TRIPS = 30
WEEKDAYS = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag",
            "Samstag", "Sonntag"]
MONTHS = {"01": "Januar", "02": "Februar", "03": "März", "04": "April",
          "05": "Mai", "06": "Juni", "07": "Juli", "08": "August",
          "09": "September", "10": "Oktober", "11": "November",
          "12": "Dezember"}
DEFAULT_ROUTE = ("Leipzig Hbf", "Erfurt Hbf", "München Hbf")


# Loading ------------------------------------------------------------------

def data_ready():
    """True once ``src/build_data.py`` has written its files."""
    return (DATA_DIR / "report.json").exists()


@st.cache_data
def load_tables():
    """Small precomputed tables, read once per server process."""
    return {
        "catalog": pd.read_parquet(DATA_DIR / "catalog.parquet"),
        "profile": pd.read_parquet(DATA_DIR / "profile.parquet"),
        "weekly": pd.read_parquet(DATA_DIR / "weekly.parquet"),
        "daily": pd.read_parquet(DATA_DIR / "daily.parquet"),
        "report": json.loads((DATA_DIR / "report.json").read_text("utf-8")),
    }


@st.cache_resource
def load_model():
    """Quantile models, encodings and calibration shifts."""
    return joblib.load(DATA_DIR / "model.joblib")


# Formatting ---------------------------------------------------------------

def month_name(month):
    """'2026-08' -> 'August 2026'."""
    year, number = month.split("-")
    return f"{MONTHS[number]} {year}"


def clock(minutes):
    """Minutes after midnight -> 'HH:MM', wrapping over midnight."""
    minutes = int(round(minutes)) % (24 * 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def to_minutes(text):
    """'HH:MM' -> minutes after midnight."""
    hours, minutes = text.split(":")
    return int(hours) * 60 + int(minutes)


def de(number, digits=1):
    """German decimal comma."""
    return f"{number:,.{digits}f}".replace(",", " ").replace(".", ",") \
        .replace(" ", ".")


def percent(share, digits=0):
    """0.734 -> '73 %'."""
    return f"{de(100 * share, digits)} %"


def chance(prob):
    """Probability for display, rounded to 5 % and honest at the edges."""
    if prob < 0.1:
        return "unter 10 %"
    if prob > 0.9:
        return "über 90 %"
    return f"etwa {int(round(prob * 20) * 5)} %"


# Trains -------------------------------------------------------------------

@st.cache_data
def train_labels(catalog):
    """Readable label per train: number, first and last stop, time."""
    first = catalog.groupby("train").first()
    last = catalog.groupby("train").last()
    labels = (first.index + " · " + first["st"] + " → " + last["st"]
              + " (ab " + first["dep_time"].fillna("") + ")")
    order = sorted(labels.index, key=lambda t: (t.split()[0],
                                                int(t.split()[1])
                                                if t.split()[1].isdigit()
                                                else 0))
    return labels.loc[order]


def default_train(catalog):
    """A train that runs Leipzig -> Erfurt -> München, for the example."""
    best, best_n = None, -1
    for train, stops in catalog.groupby("train"):
        names = list(stops["st"])
        if all(s in names for s in DEFAULT_ROUTE):
            idx = [names.index(s) for s in DEFAULT_ROUTE]
            if idx == sorted(idx) and stops["n_trips"].iloc[0] > best_n:
                best, best_n = train, stops["n_trips"].iloc[0]
    return best or catalog["train"].iloc[0]


def stops_of(catalog, train):
    """Stop list of one train, in order."""
    return catalog[catalog["train"] == train].reset_index(drop=True)


def profile_of(profile, train, group):
    """Profile rows of one train for one day group, keyed by station."""
    rows = profile[(profile["train"] == train) & (profile["group"] == group)]
    rows = rows.set_index("st")
    return rows[~rows.index.duplicated()]


# Estimate -----------------------------------------------------------------

@dataclass
class Estimate:
    """Result for one input: quantiles at every later stop up to the goal."""

    stops: pd.DataFrame        # later stops with q10..q90 (calibrated)
    raw: pd.DataFrame          # the same before calibration
    features: pd.DataFrame     # model input, one row per later stop
    planned_arrival: int       # minutes after midnight at the goal
    delay: int

    @property
    def goal(self):
        """Quantiles at the goal stop."""
        return self.stops.iloc[-1]

    def prob_at_most(self, minutes):
        """P(delay at the goal <= minutes), read off the five quantiles."""
        return prob_at_most(self.goal[QUANTILE_NAMES].to_numpy(dtype=float),
                            minutes)


def prob_at_most(quantiles, minutes):
    """Linear interpolation between the five quantiles.

    Outside the 10 % and 90 % quantile we only know the direction, so we
    return 0.05 or 0.95 and the app shows "unter 10 %" / "über 90 %".
    """
    if minutes < quantiles[0]:
        return 0.05
    if minutes >= quantiles[-1]:
        return 0.95
    return float(np.interp(minutes, quantiles, QUANTILE_LEVELS))


def estimate(bundle, stops, start, goal, delay, weekday):
    """Arrival delay quantiles from ``start`` (now) to every stop up to goal.

    ``weekday`` is 1 (Monday) to 7 (Sunday) like during training.
    """
    dep_start = stops["dep_min"].iloc[start]
    hour = to_minutes(stops["dep_time"].iloc[start]) // 60
    rows = []
    for j in range(start + 1, goal + 1):
        rows.append({
            "tt": stops["tt"].iloc[0], "train": stops["train"].iloc[0],
            "origin": stops["st"].iloc[start], "dest": stops["st"].iloc[j],
            "n_stops": j - start,
            "plan_min": int(stops["arr_min"].iloc[j] - dep_start),
            "dep_d": delay, "hr": hour, "wd": weekday,
        })
    frame = pd.DataFrame(rows)
    shown = frame.copy()
    for column, values in bundle["categories"].items():
        known = frame[column].where(frame[column].isin(values), "Sonstige")
        frame[column] = pd.Categorical(known, categories=values)
    frame["rate"] = frame["train"].map(bundle["rates"]).fillna(
        bundle["overall_rate"])
    shown["rate"] = frame["rate"]
    shown["origin_known"] = frame["origin"].astype(str) != "Sonstige"
    shown["dest_known"] = frame["dest"].astype(str) != "Sonstige"
    raw = np.column_stack([bundle["models"][q].predict(
        frame[bundle["features"]]) for q in QUANTILE_NAMES])
    shifts = np.array([bundle["shifts"][q] for q in QUANTILE_NAMES])
    cal = np.sort(raw + shifts, axis=1)
    raw = np.sort(raw, axis=1)
    later = stops.iloc[start + 1:goal + 1].reset_index(drop=True)
    first_clock = to_minutes(stops["dep_time"].iloc[0]
                             or stops["arr_time"].iloc[0])
    planned = first_clock + int(stops["arr_min"].iloc[goal])
    return Estimate(
        stops=later.assign(**dict(zip(QUANTILE_NAMES, cal.T))),
        raw=later.assign(**dict(zip(QUANTILE_NAMES, raw.T))),
        features=shown, planned_arrival=planned, delay=delay)


def trips_behind(prof, stops, start, goal):
    """How many earlier trips the estimate can lean on (the smaller count
    of trips with a known delay at the current stop and at the goal)."""
    names = [stops["st"].iloc[start], stops["st"].iloc[goal]]
    counts = [int(prof["n"].get(name, 0)) for name in names]
    return min(counts)
