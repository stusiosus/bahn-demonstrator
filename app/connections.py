"""Find direct and one-change connections in the train catalog.

The catalog holds one typical stop sequence per train with planned clock
times. We assume every train runs daily at these times, which is good
enough for a prototype but not a real timetable.
"""

import numpy as np
import pandas as pd

MIN_CHANGE_MINUTES = 6
MAX_CHANGE_MINUTES = 120
SEARCH_WINDOW_MINUTES = 6 * 60
# The forecast models were trained for at most this many stops ahead.
MAX_STOPS_AHEAD = 20
DAY = 24 * 60


def _parse_clock(value):
    """'HH:MM' to minutes since midnight, NaN if missing."""
    if not isinstance(value, str):
        return np.nan
    hours, minutes = value.split(":")
    return int(hours) * 60 + int(minutes)


def stop_times(trains):
    """Per stop: planned arrival/departure in minutes, monotonic per train.

    Times after midnight are pushed past 1440 so a train's times always
    increase along its route.
    """
    frames = []
    for train, stops in trains.sort_values(["train", "k"]).groupby("train"):
        arr = np.array(stops["arr_time"].map(_parse_clock), dtype=float)
        dep = np.array(stops["dep_time"].map(_parse_clock), dtype=float)
        offset, last = 0, -np.inf
        for i in range(len(stops)):
            for times in (arr, dep):
                if not np.isnan(times[i]):
                    if times[i] + offset < last:
                        offset += DAY
                    times[i] += offset
                    last = times[i]
        frames.append(pd.DataFrame({
            "train": train, "tt": stops["tt"].to_numpy(),
            "idx": np.arange(len(stops)), "st": stops["st"].to_numpy(),
            "arr_min": arr, "dep_min": dep,
            "lat": stops["lat"].to_numpy(), "lon": stops["lon"].to_numpy(),
        }))
    return pd.concat(frames, ignore_index=True)


def leg_table(times):
    """All rideable (from, to) pairs within one train, up to 20 stops apart."""
    left = times[times["dep_min"].notna()][["train", "idx", "st", "dep_min"]]
    right = times[times["arr_min"].notna()][["train", "idx", "st", "arr_min"]]
    legs = left.merge(right, on="train", suffixes=("_from", "_to"))
    legs = legs[(legs["idx_to"] > legs["idx_from"])
                & (legs["idx_to"] - legs["idx_from"] <= MAX_STOPS_AHEAD)]
    legs = legs.rename(columns={"idx_from": "from_idx", "idx_to": "to_idx",
                                "st_from": "from_st", "st_to": "to_st"})
    legs["dur"] = legs["arr_min"] - legs["dep_min"]
    legs["dep_clock"] = legs["dep_min"] % DAY
    return legs.reset_index(drop=True)


def _after(clock, start):
    """Minutes from ``start`` until ``clock`` on a 24h circle."""
    return (clock - start) % DAY


def _leg_dict(row, suffix=""):
    return {key: row[f"{key}{suffix}"] for key in
            ("train", "from_idx", "to_idx", "from_st", "to_st")}


def search(legs, origin, dest, depart_after, via=None, max_results=3):
    """Earliest-arriving connections with at most one change.

    ``depart_after`` is in minutes since midnight. With ``via`` the change
    (or a pass-through of a direct train) must happen at that station.
    Returns a list of dicts with ``legs``, ``dep``, ``arr`` and ``changes``;
    ``dep``/``arr`` are minutes on the timeline starting at midnight of
    the travel day. If nothing leaves within six hours (late at night),
    the search is repeated over the full day.
    """
    options = _search(legs, origin, dest, depart_after, via,
                      SEARCH_WINDOW_MINUTES)
    if not options:
        options = _search(legs, origin, dest, depart_after, via, DAY)
    return options[:max_results]


def _search(legs, origin, dest, depart_after, via, window):
    first = legs[legs["from_st"] == origin].copy()
    first["wait"] = _after(first["dep_clock"], depart_after)
    first = first[first["wait"] <= window]
    first["dep"] = depart_after + first["wait"]
    first["arr"] = first["dep"] + first["dur"]
    options = []

    direct = first[first["to_st"] == dest]
    if via is not None:
        passes = legs[(legs["from_st"] == origin) & (legs["to_st"] == via)]
        direct = direct.merge(passes[["train", "to_idx"]].rename(
            columns={"to_idx": "via_idx"}), on="train")
        direct = direct[direct["via_idx"] < direct["to_idx"]]
    for row in direct.itertuples(index=False):
        row = row._asdict()
        options.append({"legs": [_leg_dict(row)], "dep": row["dep"],
                        "arr": row["arr"], "changes": 0})

    feeders = first if via is None else first[first["to_st"] == via]
    feeders = feeders[feeders["to_st"] != dest]
    onward = legs[legs["to_st"] == dest]
    pairs = feeders.merge(onward, left_on="to_st", right_on="from_st",
                          suffixes=("", "_2"))
    pairs = pairs[pairs["train"] != pairs["train_2"]]
    pairs["change"] = _after(pairs["dep_clock_2"], pairs["arr"] % DAY)
    pairs = pairs[pairs["change"].between(MIN_CHANGE_MINUTES,
                                          MAX_CHANGE_MINUTES)]
    pairs["arr_total"] = pairs["arr"] + pairs["change"] + pairs["dur_2"]
    # For every first train keep only its best onward connection.
    pairs = pairs.sort_values("arr_total").drop_duplicates("train")
    for row in pairs.itertuples(index=False):
        row = row._asdict()
        options.append({"legs": [_leg_dict(row), _leg_dict(row, "_2")],
                        "dep": row["dep"], "arr": row["arr_total"],
                        "changes": 1})

    options.sort(key=lambda o: (o["arr"], o["changes"], -o["dep"]))
    return _drop_dominated(options)


def _drop_dominated(options):
    """Remove options that leave earlier and arrive later than another."""
    kept = []
    for option in options:
        if not any(o["dep"] >= option["dep"] and o["arr"] <= option["arr"]
                   and o["changes"] <= option["changes"] for o in kept):
            kept.append(option)
    return kept


def next_departure(legs, from_st, to_st, after_clock, exclude_train):
    """The next train from ``from_st`` to ``to_st`` after a clock time."""
    candidates = legs[(legs["from_st"] == from_st) & (legs["to_st"] == to_st)
                      & (legs["train"] != exclude_train)].copy()
    if candidates.empty:
        return None
    candidates["wait"] = _after(candidates["dep_clock"], after_clock)
    candidates = candidates[(candidates["wait"] > 0)
                            & (candidates["wait"] <= MAX_CHANGE_MINUTES * 2)]
    if candidates.empty:
        return None
    best = candidates.sort_values("wait").iloc[0]
    return {**_leg_dict(best), "wait": float(best["wait"])}
