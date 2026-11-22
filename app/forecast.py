"""Forecast arrival delays for a connection, including one change.

The quantile models give the 10/25/50/75/90 % quantiles of the arrival
delay. For a change we simulate the trip many times: draw the arrival delay
of the first train and the departure delay of the second, check whether the
change works, and if not, put the traveller on the next train (Monte Carlo).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from connections import DAY, MIN_CHANGE_MINUTES, next_departure

N_SAMPLES = 2000
QUANTILE_NAMES = ["q10", "q25", "q50", "q75", "q90"]
QUANTILE_LEVELS = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
# Levels of the interpolation points including the extrapolated tails.
LEVELS = np.concatenate([[0.0], QUANTILE_LEVELS, [1.0]])
# Delay buckets for the result chart, finer in the first ten minutes.
BUCKETS = [(-np.inf, 1, "unter 1"), (1, 3, "1–3"), (3, 6, "3–6"),
           (6, 10, "6–10"), (10, 15, "10–15"), (15, 20, "15–20"),
           (20, 30, "20–30"), (30, 60, "30–60"), (60, np.inf, "über 60")]


@dataclass
class Forecast:
    """Everything the app needs to show one forecast."""

    stops: pd.DataFrame          # per stop: leg, st, lat, lon, planned, q10..q90
    planned_arrival: float       # minutes on the travel-day timeline
    samples: np.ndarray          # simulated arrival delays at the destination
    p_change: float | None = None
    change_station: str | None = None
    fallback: dict | None = None

    def quantile(self, q):
        """Quantile of the simulated arrival delay."""
        return float(np.nanquantile(self.samples, q))

    def bucket_shares(self):
        """Share of simulations per delay bucket."""
        valid = self.samples[~np.isnan(self.samples)]
        return pd.DataFrame({
            "bucket": [label for _, _, label in BUCKETS],
            "share": [np.mean((valid >= lo) & (valid < hi))
                      for lo, hi, _ in BUCKETS],
        })


def sample_quantiles(quantiles, rng, size=None):
    """Draw delays from a distribution given by its five quantiles.

    ``quantiles`` has the five quantile values in its last axis. Between
    them we interpolate linearly; the tails are extended so that late
    delays get a longer tail than early arrivals.
    """
    q = np.asarray(quantiles, dtype=float)
    low = np.maximum(q[..., 0] - (q[..., 1] - q[..., 0]), -10)
    high = q[..., -1] + 2 * (q[..., -1] - q[..., -2])
    points = np.concatenate([low[..., None], q, high[..., None]], axis=-1)
    shape = size if size is not None else points.shape[:-1]
    u = rng.random(shape)
    points = np.broadcast_to(points, (*np.shape(u), len(LEVELS)))
    seg = np.clip(np.searchsorted(LEVELS, u, side="right") - 1,
                  0, len(LEVELS) - 2)
    left = np.take_along_axis(points, seg[..., None], -1)[..., 0]
    right = np.take_along_axis(points, seg[..., None] + 1, -1)[..., 0]
    lo, hi = LEVELS[seg], LEVELS[seg + 1]
    return left + (u - lo) / (hi - lo) * (right - left)


def _features(rows, categories):
    """Encode station and train type columns like during training."""
    frame = pd.DataFrame(rows)
    for column, values in categories.items():
        known = frame[column].where(frame[column].isin(values), "Sonstige")
        frame[column] = pd.Categorical(known, categories=values)
    return frame


def _predict(bundle, frame, with_delay):
    """Five ordered quantiles per row."""
    variant = "mit_verspaetung" if with_delay else "ohne_verspaetung"
    models = bundle["models"][variant]
    columns = bundle["features"][variant]
    pred = np.column_stack([models[name].predict(frame[columns])
                            for name in QUANTILE_NAMES])
    pred.sort(axis=1)  # quantile models can cross; keep them ordered
    return pred


def leg_quantiles(bundle, train_stops, start, end, weekday, delay=None):
    """Quantiles of the arrival delay at every stop from ``start`` to ``end``."""
    dep = train_stops["dep_min"].to_numpy()
    arr = train_stops["arr_min"].to_numpy()
    rows = [{"tt": train_stops["tt"].iloc[0],
             "origin": train_stops["st"].iloc[start],
             "dest": train_stops["st"].iloc[j], "n_stops": j - start,
             "plan_min": arr[j] - dep[start],
             "hr": int(dep[start] // 60) % 24, "wd": weekday,
             "dep_d": delay or 0}
            for j in range(start + 1, end + 1)]
    pred = _predict(bundle, _features(rows, bundle["categories"]),
                    delay is not None)
    result = train_stops.iloc[start + 1:end + 1].copy()
    result[QUANTILE_NAMES] = pred
    return result


def _start_row(train_stops, idx, values):
    """The boarding stop, with a fixed or simulated departure delay."""
    row = train_stops.iloc[[idx]].copy()
    row[QUANTILE_NAMES] = np.broadcast_to(values, (1, len(QUANTILE_NAMES)))
    return row


def _planned(table, shift):
    """Planned clock time per stop: departure at the first row, else arrival."""
    planned = table["arr_min"].fillna(table["dep_min"]) + shift
    planned.iloc[0] = table["dep_min"].iloc[0] + shift
    return planned


def _train(times, name):
    return times[times["train"] == name].reset_index(drop=True)


def forecast(bundle, times, legs, connection, weekday, current_delay,
             first_departure, seed=0):
    """Forecast a direct or one-change connection."""
    rng = np.random.default_rng(seed)
    leg1 = connection["legs"][0]
    stops1 = _train(times, leg1["train"])
    shift1 = connection["dep"] - stops1["dep_min"].iloc[leg1["from_idx"]]
    q1 = leg_quantiles(bundle, stops1, leg1["from_idx"], leg1["to_idx"],
                       weekday, current_delay)
    table1 = pd.concat([_start_row(stops1, leg1["from_idx"],
                                   float(current_delay or 0)), q1])
    table1 = table1.assign(leg=1, planned=lambda t: _planned(t, shift1))
    arr1_delay = sample_quantiles(q1[QUANTILE_NAMES].iloc[-1], rng,
                                  size=N_SAMPLES)

    if len(connection["legs"]) == 1:
        return Forecast(stops=table1.reset_index(drop=True),
                        planned_arrival=connection["arr"], samples=arr1_delay)

    # One change: when does train 2 actually leave the change station?
    leg2 = connection["legs"][1]
    stops2 = _train(times, leg2["train"])
    if leg2["from_idx"] == 0:
        dep2_quantiles = [first_departure[name] for name in QUANTILE_NAMES]
    else:
        dep2_quantiles = leg_quantiles(bundle, stops2, 0, leg2["from_idx"],
                                       weekday)[QUANTILE_NAMES].iloc[-1]
    dep2_delay = np.clip(sample_quantiles(dep2_quantiles, rng,
                                          size=N_SAMPLES), 0, 180)

    duration2 = (stops2["arr_min"].iloc[leg2["to_idx"]]
                 - stops2["dep_min"].iloc[leg2["from_idx"]])
    planned_dep2 = connection["arr"] - duration2
    planned_arr1 = table1["planned"].iloc[-1]
    caught = (planned_arr1 + arr1_delay + MIN_CHANGE_MINUTES
              <= planned_dep2 + dep2_delay)

    # Arrival of train 2, given how late it actually left. The model only
    # needs to run once per distinct minute of departure delay.
    minutes, which = np.unique(np.round(dep2_delay), return_inverse=True)
    rows = [{"tt": stops2["tt"].iloc[0], "origin": leg2["from_st"],
             "dest": leg2["to_st"],
             "n_stops": leg2["to_idx"] - leg2["from_idx"],
             "plan_min": duration2, "hr": int(planned_dep2 // 60) % 24,
             "wd": weekday, "dep_d": d} for d in minutes]
    q2 = _predict(bundle, _features(rows, bundle["categories"]), True)[which]
    arrival = connection["arr"] + sample_quantiles(q2, rng)

    # Missed the change: take the next train on the same relation.
    fallback = next_departure(legs, leg2["from_st"], leg2["to_st"],
                              planned_dep2 % DAY, leg2["train"])
    arrival_missed = np.full(N_SAMPLES, np.nan)
    if fallback is not None:
        stops3 = _train(times, fallback["train"])
        q3 = leg_quantiles(bundle, stops3, fallback["from_idx"],
                           fallback["to_idx"], weekday)
        duration3 = (stops3["arr_min"].iloc[fallback["to_idx"]]
                     - stops3["dep_min"].iloc[fallback["from_idx"]])
        fallback["planned_arrival"] = planned_dep2 + fallback["wait"] + duration3
        arrival_missed = fallback["planned_arrival"] + sample_quantiles(
            q3[QUANTILE_NAMES].iloc[-1], rng, size=N_SAMPLES)
    arrival = np.where(caught, arrival, arrival_missed)

    # Per-stop band for the second train, starting from its typical
    # departure delay; the destination row shows the full simulation,
    # including the risk of missing the change.
    shift2 = planned_dep2 - stops2["dep_min"].iloc[leg2["from_idx"]]
    middle = leg_quantiles(bundle, stops2, leg2["from_idx"], leg2["to_idx"],
                           weekday, float(np.median(dep2_delay)))
    table2 = pd.concat([_start_row(stops2, leg2["from_idx"],
                                   np.quantile(dep2_delay, QUANTILE_LEVELS)),
                        middle])
    table2 = table2.assign(leg=2, planned=lambda t: _planned(t, shift2))
    delays = arrival - connection["arr"]
    table2.loc[table2.index[-1], QUANTILE_NAMES] = np.nanquantile(
        delays, QUANTILE_LEVELS)
    return Forecast(stops=pd.concat([table1, table2], ignore_index=True),
                    planned_arrival=connection["arr"], samples=delays,
                    p_change=float(np.mean(caught)),
                    change_station=leg2["from_st"], fallback=fallback)
