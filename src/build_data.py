"""Precompute everything the demonstrator needs.

Three whole months are used, one per role, so that no day ends up in more
than one role:

- learn month (default 2026-08): fit the quantile models,
- calibration month (default 2026-09): shift the quantiles until they hold,
- test month (default 2026-10): measure accuracy on unseen data.

All three months together are the "earlier trips" shown in the profile.

Outputs in ``data/processed/app`` (small files, read by the app):

- ``catalog.parquet``: typical stop list of each train with planned times
- ``profile.parquet``: per train, stop and day group the delay statistics
- ``weekly.parquet``: delay gain per section and calendar week (all trains)
- ``daily.parquet``: number of recorded stops per day (data gaps)
- ``model.joblib``: quantile models, encodings and calibration shifts
- ``report.json``: data counts and test results for the method page

Usage:
    python src/build_data.py
"""

import argparse
import json
import logging
import time
import urllib.request
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

DATA_URL = ("https://huggingface.co/datasets/piebro/deutsche-bahn-data/"
            "resolve/main/monthly_processed_data/data-{month}.parquet")
TRAIN_TYPES = ("ICE", "IC", "EC", "ECE")
# Delays outside this range are treated as data errors (minutes).
MIN_PLAUSIBLE_DELAY, MAX_PLAUSIBLE_DELAY = -60, 300
# The estimate starts from a known current delay in this range (minutes).
MIN_CURRENT_DELAY, MAX_CURRENT_DELAY = 0, 180
MAX_STOPS_AHEAD = 20
# HistGradientBoosting supports at most 255 categories per feature.
MAX_STATIONS = 240
QUANTILES = {"q10": 0.1, "q25": 0.25, "q50": 0.5, "q75": 0.75, "q90": 0.9}
TRAIN_SAMPLE = 600_000
# Prior weight (in hours of travel) that pulls a train's rate to the mean.
RATE_PRIOR_HOURS = 10
THRESHOLDS = (5, 10, 15, 30)
DAY_GROUPS = {"alle": (1, 2, 3, 4, 5, 6, 7), "werktags": (1, 2, 3, 4, 5),
              "wochenende": (6, 7)}
DISTANCE_BINS = [0, 2, 5, 8, MAX_STOPS_AHEAD]
DISTANCE_LABELS = ["1–2", "3–5", "6–8", "9+"]

log = logging.getLogger(__name__)


# Loading ------------------------------------------------------------------

def download(month, raw_dir):
    """Download one month unless it is already there."""
    target = raw_dir / f"data-{month}.parquet"
    if target.exists():
        log.info("Using cached %s", target)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    log.info("Downloading %s", month)
    urllib.request.urlretrieve(DATA_URL.format(month=month), part)
    part.rename(target)
    return target


def load_stops(con, files):
    """One row per stop of a long-distance trip, delays cleaned.

    A trip that runs over midnight at the end of a month appears in two
    monthly files; we keep each stop once and assign the trip to the day on
    which it started.
    """
    types = ", ".join(f"'{t}'" for t in TRAIN_TYPES)
    union = " union all ".join(
        f"select * from '{path}' where train_type in ({types})"
        for path in files)
    con.sql(f"""
        create or replace table raw as
        select
            train_line_ride_id || '-'
                || regexp_extract(id, '-([0-9]+)-[0-9]+$', 1) as trip,
            train_type as tt,
            train_type || ' ' || train_number as train,
            train_line_station_num as k,
            station_name as st,
            arrival_planned_time as ap,
            departure_planned_time as dp,
            date_diff('minute', arrival_planned_time, arrival_change_time)
                as arr_raw,
            date_diff('minute', departure_planned_time,
                      departure_change_time) as dep_raw,
            coalesce(arrival_is_canceled, false) as arr_x,
            coalesce(departure_is_canceled, false) as dep_x
        from ({union})
        qualify row_number() over (
            partition by train_line_ride_id, id order by time desc) = 1
    """)
    con.sql(f"""
        create or replace table stops as
        with s as (
            select *,
                min(coalesce(dp, ap)) over (partition by trip) as trip_start
            from raw
        )
        select trip, tt, train, k, st, ap, dp, arr_x, dep_x,
            case when not arr_x and arr_raw between {MIN_PLAUSIBLE_DELAY}
                 and {MAX_PLAUSIBLE_DELAY} then arr_raw end as arr_d,
            case when not dep_x and dep_raw between {MIN_PLAUSIBLE_DELAY}
                 and {MAX_PLAUSIBLE_DELAY} then dep_raw end as dep_d,
            (arr_raw > {MAX_PLAUSIBLE_DELAY}
             or dep_raw > {MAX_PLAUSIBLE_DELAY}) as implausible,
            strftime(trip_start, '%Y-%m') as month,
            cast(trip_start as date) as day,
            isodow(trip_start) as wd
        from s
    """)


# Data quality -------------------------------------------------------------

def data_report(con, files, months):
    """Counts per month that the method page shows."""
    rows = []
    for month, path in zip(months, files):
        all_rows = con.sql(f"select count(*) from '{path}'").fetchall()[0][0]
        stats = con.sql(f"""
            with t as (
                select trip, count(*) as n, max(k) - min(k) + 1 as span
                from stops where month = '{month}' group by trip
            )
            select
                (select count(*) from stops where month = '{month}'),
                count(*),
                avg((n = span)::int),
                (select count(distinct train) from stops
                 where month = '{month}'),
                (select sum(implausible::int) from stops
                 where month = '{month}'),
                (select avg(arr_x::int) from stops
                 where month = '{month}' and ap is not null)
            from t
        """).fetchall()[0]
        rows.append({"month": month, "rows_all": int(all_rows),
                     "stops": int(stats[0]), "trips": int(stats[1]),
                     "complete_share": float(stats[2]),
                     "trains": int(stats[3]), "implausible": int(stats[4]),
                     "cancel_share": float(stats[5])})
    return rows


def daily_counts(con, months):
    """Recorded stops per day, flagged when far below a normal day."""
    month_list = ", ".join(f"'{m}'" for m in months)
    daily = con.sql(f"""
        select day, wd, count(*) as stops from stops
        where month in ({month_list})
        group by 1, 2 order by 1
    """).df()
    usual = daily.groupby("wd")["stops"].transform("median")
    daily["gap"] = daily["stops"] < 0.7 * usual
    return daily


# Profile ------------------------------------------------------------------

def catalog(con):
    """Most common stop list per train with planned times of one example."""
    return con.sql("""
        with seq as (
            select trip, train, tt, string_agg(st, '|' order by k) as stops
            from stops group by 1, 2, 3
        ),
        best as (
            select train, tt, stops, count(*) as n_trips,
                   row_number() over (partition by train
                                      order by count(*) desc) as rnk
            from seq group by 1, 2, 3
        ),
        example as (
            select b.train, b.tt, b.n_trips, max(s.trip) as trip
            from best b join seq s using (train, stops)
            where b.rnk = 1 and b.n_trips >= 5
            group by 1, 2, 3
        )
        select e.train, e.tt, e.n_trips, row_number() over (
                   partition by e.train order by t.k) - 1 as pos,
               t.st,
               strftime(t.ap, '%H:%M') as arr_time,
               strftime(t.dp, '%H:%M') as dep_time,
               date_diff('minute', min(coalesce(t.dp, t.ap))
                         over (partition by e.train),
                         coalesce(t.ap, t.dp)) as arr_min,
               date_diff('minute', min(coalesce(t.dp, t.ap))
                         over (partition by e.train),
                         coalesce(t.dp, t.ap)) as dep_min
        from example e join stops t on t.trip = e.trip
        order by e.train, t.k
    """).df()


def profile(con):
    """Delay statistics per train, stop and day group.

    ``delay`` at a stop is the arrival delay, at the first stop the
    departure delay. ``run_gain`` is the delay added on the way to this
    stop (arrival delay here minus departure delay at the previous stop),
    ``dwell_gain`` the delay added while standing here.
    """
    frames = []
    for group, days in DAY_GROUPS.items():
        day_list = ", ".join(map(str, days))
        frame = con.sql(f"""
            with s as (
                select *,
                    coalesce(arr_d, case when ap is null then dep_d end)
                        as delay,
                    arr_d - lag(dep_d) over (partition by trip order by k)
                        as run_gain,
                    dep_d - arr_d as dwell_gain
                from stops
            )
            select train, st,
                count(distinct trip) as n_planned,
                count(delay) as n,
                avg((arr_x or (ap is null and dep_x))::int) as cancel_share,
                quantile_cont(delay, 0.1) as p10,
                quantile_cont(delay, 0.5) as p50,
                quantile_cont(delay, 0.9) as p90,
                avg((delay <= 5)::int) filter (where delay is not null)
                    as punctual_share,
                avg(run_gain) as run_gain,
                count(run_gain) as n_run,
                avg(dwell_gain) as dwell_gain
            from s where wd in ({day_list})
            group by 1, 2
        """).df()
        frame["group"] = group
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def weekly(con):
    """Mean delay gain per section and calendar week, over all trains."""
    return con.sql("""
        with s as (
            select st, day, lag(st) over w as von,
                   arr_d - lag(dep_d) over w as gain
            from stops window w as (partition by trip order by k)
        )
        select von, st as nach, date_trunc('week', day) as week,
               count(gain) as n, avg(gain) as gain
        from s where von is not null and gain is not null
        group by 1, 2, 3
    """).df()


# Model --------------------------------------------------------------------

def pairs(con, month):
    """One example per pair of a stop and a later stop on the same trip."""
    return con.sql(f"""
        select a.trip, a.tt, a.train, a.st as origin, b.st as dest,
               a.dep_d, b.arr_d as target, b.k - a.k as n_stops,
               date_diff('minute', a.dp, b.ap) as plan_min,
               hour(a.dp) as hr, a.wd
        from stops a
        join stops b
          on a.trip = b.trip and b.k > a.k and b.k <= a.k + {MAX_STOPS_AHEAD}
        where a.month = '{month}'
          and a.dep_d between {MIN_CURRENT_DELAY} and {MAX_CURRENT_DELAY}
          and b.arr_d is not null and a.dp is not null and b.ap is not null
    """).df()


def train_rates(con, month):
    """How much delay each train typically collects per hour of travel.

    Per trip: arrival delay at the last stop minus departure delay at the
    first, divided by the planned travel time. Summed over all trips of a
    train in the learn month and pulled towards the overall mean, so that a
    train with few trips does not get an extreme value.
    """
    per_trip = con.sql(f"""
        with s as (
            select trip, train,
                first(dep_d order by k) filter (where dep_d is not null)
                    as d0,
                last(arr_d order by k) filter (where arr_d is not null)
                    as d1,
                first(dp order by k) filter (where dep_d is not null) as t0,
                last(ap order by k) filter (where arr_d is not null) as t1
            from stops where month = '{month}' group by 1, 2
        )
        select train, d1 - d0 as gain,
               date_diff('minute', t0, t1) / 60.0 as hours
        from s where t1 > t0
    """).df()
    overall = per_trip["gain"].sum() / per_trip["hours"].sum()
    sums = per_trip.groupby("train")[["gain", "hours"]].sum()
    rate = ((sums["gain"] + RATE_PRIOR_HOURS * overall)
            / (sums["hours"] + RATE_PRIOR_HOURS))
    return rate.rename("rate"), float(overall)


def encode(frame, categories, rates, overall_rate):
    """Model input: categoricals for stations and train type, train rate."""
    frame = frame.copy()
    for column, values in categories.items():
        known = frame[column].where(frame[column].isin(values), "Sonstige")
        frame[column] = pd.Categorical(known, categories=values)
    frame["rate"] = frame["train"].map(rates).fillna(overall_rate)
    return frame


def make_categories(train):
    """Category lists from the learn month; rare stations become one group."""
    categories = {"tt": sorted(train["tt"].unique()) + ["Sonstige"]}
    for column in ("origin", "dest"):
        top = train[column].value_counts().index[:MAX_STATIONS]
        categories[column] = sorted(top) + ["Sonstige"]
    return categories


FEATURES = ["tt", "rate", "origin", "dest", "n_stops", "plan_min",
            "dep_d", "hr", "wd"]


def fit_models(train):
    """One gradient boosting model per quantile."""
    sample = train.sample(min(len(train), TRAIN_SAMPLE), random_state=0)
    models = {}
    for name, level in QUANTILES.items():
        start = time.time()
        model = HistGradientBoostingRegressor(
            loss="quantile", quantile=level, max_iter=300,
            categorical_features="from_dtype", random_state=0)
        model.fit(sample[FEATURES], sample["target"])
        models[name] = model
        log.info("Fitted %s in %.0fs", name, time.time() - start)
    return models


def predict(models, frame, shifts=None):
    """Five ordered quantiles per row, optionally calibrated."""
    pred = np.column_stack([models[name].predict(frame[FEATURES])
                            for name in QUANTILES])
    if shifts is not None:
        pred = pred + np.array([shifts[name] for name in QUANTILES])
    pred.sort(axis=1)  # quantile models can cross; keep them ordered
    return pred


def calibration_shifts(pred, target):
    """Shift per quantile so that it holds exactly in the calibration month.

    For the 90 % quantile we want 90 % of the real values at or below it.
    The shift is the 90 % quantile of (real value minus prediction).
    """
    return {name: float(np.quantile(target - pred[:, i], level))
            for i, (name, level) in enumerate(QUANTILES.items())}


def prob_at_most(pred, x):
    """P(delay <= x) read off the five quantiles by linear interpolation.

    Below the 10 % quantile we only know "under 10 %", above the 90 %
    quantile only "over 90 %"; there we return 0.05 and 0.95.
    """
    levels = np.array(list(QUANTILES.values()))
    out = np.empty(len(pred))
    for i, row in enumerate(pred):
        if x < row[0]:
            out[i] = 0.05
        elif x >= row[-1]:
            out[i] = 0.95
        else:
            out[i] = np.interp(x, row, levels)
    return out


def pinball(target, pred):
    """Mean quantile loss over the five quantiles."""
    losses = []
    for i, level in enumerate(QUANTILES.values()):
        diff = target - pred[:, i]
        losses.append(np.mean(np.maximum(level * diff, (level - 1) * diff)))
    return float(np.mean(losses))


def evaluate(models, shifts, test, learn):
    """Compare model and two comparison rules on the test month."""
    raw = predict(models, test)
    cal = predict(models, test, shifts)
    y = test["target"].to_numpy()
    usual = (learn["target"] - learn["dep_d"]).groupby(
        [learn["origin"], learn["dest"]], observed=True).median()
    added = test.join(usual.rename("usual"), on=["origin", "dest"])["usual"]
    rules = {
        "Verspätung bleibt gleich": test["dep_d"].to_numpy(dtype=float),
        "plus üblicher Zuwachs": (test["dep_d"] + added.fillna(
            usual.median())).to_numpy(dtype=float),
    }
    mae = {name: float(np.mean(np.abs(y - p))) for name, p in rules.items()}
    mae["Modell"] = float(np.mean(np.abs(y - cal[:, 2])))
    inside = lambda p: float(np.mean((y >= p[:, 0]) & (y <= p[:, 4])))
    hits = {name: float(np.mean(y <= cal[:, i]))
            for i, name in enumerate(QUANTILES)}
    hits_raw = {name: float(np.mean(y <= raw[:, i]))
                for i, name in enumerate(QUANTILES)}
    bucket = pd.cut(test["n_stops"], DISTANCE_BINS, labels=DISTANCE_LABELS)
    detail = pd.DataFrame({
        "Halte": bucket,
        "Modell": np.abs(y - cal[:, 2]),
        "Verspätung bleibt gleich":
            np.abs(y - rules["Verspätung bleibt gleich"]),
        "plus üblicher Zuwachs": np.abs(y - rules["plus üblicher Zuwachs"]),
        "Breite": cal[:, 4] - cal[:, 0],
        "Treffer": (y >= cal[:, 0]) & (y <= cal[:, 4]),
    })
    by_distance = detail.groupby("Halte", observed=True).agg(
        n=("Modell", "size"), **{c: (c, "mean") for c in detail.columns
                                 if c != "Halte"}).reset_index()
    reliability = []
    for x in THRESHOLDS:
        prob = prob_at_most(cal, x)
        real = y <= x
        bins = pd.cut(prob, [0, 0.2, 0.4, 0.6, 0.8, 1.0],
                      include_lowest=True)
        table = pd.DataFrame({"bin": bins, "prob": prob, "real": real}) \
            .groupby("bin", observed=True).agg(
                n=("prob", "size"), predicted=("prob", "mean"),
                observed=("real", "mean")).reset_index()
        table["bin"] = table["bin"].astype(str)
        reliability.append({"x": x, "predicted": float(prob.mean()),
                            "observed": float(real.mean()),
                            "bins": table.to_dict("records")})
    return {
        "n_pairs": int(len(test)), "n_trips": int(test["trip"].nunique()),
        "mae": mae,
        "pinball_raw": pinball(y, raw), "pinball": pinball(y, cal),
        "coverage_raw": inside(raw), "coverage": inside(cal),
        "width": float(np.mean(cal[:, 4] - cal[:, 0])),
        "hits": hits, "hits_raw": hits_raw,
        "by_distance": by_distance.to_dict("records"),
        "reliability": reliability,
    }


# Main ---------------------------------------------------------------------

def main():
    """Build all files for the app."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learn-month", default="2026-08")
    parser.add_argument("--calibration-month", default="2026-09")
    parser.add_argument("--test-month", default="2026-10")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path,
                        default=Path("data/processed/app"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    months = [args.learn_month, args.calibration_month, args.test_month]
    out = args.out_dir
    report_file = out / "report.json"
    if report_file.exists() and not args.force:
        old = json.loads(report_file.read_text("utf-8"))
        if (old.get("months") == months
                and old.get("sklearn_version") == sklearn.__version__):
            log.info("Outputs are up to date, nothing to do")
            return
    out.mkdir(parents=True, exist_ok=True)

    files = [download(m, args.raw_dir) for m in months]
    con = duckdb.connect()
    start = time.time()
    load_stops(con, files)
    log.info("Loaded stops in %.0fs", time.time() - start)

    report = {"months": months, "train_types": list(TRAIN_TYPES),
              "sklearn_version": sklearn.__version__,
              "data": data_report(con, files, months)}
    daily_counts(con, months).to_parquet(out / "daily.parquet")
    cat = catalog(con)
    cat.to_parquet(out / "catalog.parquet")
    prof = profile(con)
    prof[prof["train"].isin(cat["train"])].to_parquet(out / "profile.parquet")
    sections = set(zip(cat.groupby("train")["st"].shift(), cat["st"]))
    week = weekly(con)
    keep = [pair in sections for pair in zip(week["von"], week["nach"])]
    week[keep].to_parquet(out / "weekly.parquet")
    log.info("Wrote catalog (%d trains), profile and weekly files",
             cat["train"].nunique())

    learn, calib, test = (pairs(con, m) for m in months)
    report["pairs"] = {m: int(len(p)) for m, p in zip(months, (learn, calib,
                                                              test))}
    log.info("Pairs: %s", report["pairs"])
    rates, overall_rate = train_rates(con, args.learn_month)
    categories = make_categories(learn)
    learn, calib, test = (encode(p, categories, rates, overall_rate)
                          for p in (learn, calib, test))
    models = fit_models(learn)
    shifts = calibration_shifts(predict(models, calib),
                                calib["target"].to_numpy())
    calib_pred = predict(models, calib)
    y_cal = calib["target"].to_numpy()
    report["calibration"] = {
        "shifts": shifts,
        "coverage_before": float(np.mean((y_cal >= calib_pred[:, 0])
                                         & (y_cal <= calib_pred[:, 4]))),
    }
    report["test"] = evaluate(models, shifts, test, learn)
    report["rates"] = {"overall": overall_rate,
                       "prior_hours": RATE_PRIOR_HOURS,
                       "p10": float(rates.quantile(0.1)),
                       "p90": float(rates.quantile(0.9)),
                       "n_trains": int(len(rates))}
    report["features"] = FEATURES
    report["train_sample"] = TRAIN_SAMPLE
    joblib.dump({"models": models, "shifts": shifts,
                 "categories": categories, "rates": rates,
                 "overall_rate": overall_rate, "features": FEATURES},
                out / "model.joblib", compress=3)
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                      default=str), encoding="utf-8")
    log.info("Done: MAE %s, coverage %.3f",
             json.dumps(report["test"]["mae"], ensure_ascii=False),
             report["test"]["coverage"])


if __name__ == "__main__":
    main()
