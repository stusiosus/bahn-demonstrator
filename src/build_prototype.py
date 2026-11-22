"""Precompute everything the Streamlit prototype needs.

The app itself only reads small files from ``data/processed/prototype``:

- ``segments.parquet``: delay added on each track section, per daypart
- ``dwell.parquet``: delay added while standing at a station, per daypart
- ``trains.parquet``: typical stop sequence and planned times per train
- ``models.joblib``: quantile models (10/25/50/75/90 %) with and without
  the current delay
- ``metrics.json``: test results against two rules of thumb

Usage:
    python src/build_prototype.py --train-month 2026-09 --test-month 2026-10
"""

import argparse
import json
import logging
import time
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import sklearn

from prepare_data import (DATA_URL, STATIONS_URL, add_coordinates, download,
                          load_stations)

TRAIN_TYPES = ("ICE", "IC")
MAX_PLAUSIBLE_DELAY = 300
MAX_STOPS_AHEAD = 20
# HistGradientBoosting supports at most 255 categories per feature.
MAX_STATIONS = 240
QUANTILES = {"q10": 0.1, "q25": 0.25, "q50": 0.5, "q75": 0.75, "q90": 0.9}
TRAIN_SAMPLE = 500_000
DAYPARTS = [(0, 10, "Morgen"), (10, 15, "Mittag"),
            (15, 19, "Nachmittag"), (19, 24, "Abend")]

log = logging.getLogger(__name__)


def daypart_sql(column):
    """SQL CASE expression mapping an hour column to a daypart label."""
    cases = " ".join(f"when {column} >= {lo} and {column} < {hi} then '{name}'"
                     for lo, hi, name in DAYPARTS)
    return f"case {cases} end"


def create_stops_view(con, name, parquet_path):
    """Register a cleaned per-stop view for ICE/IC trains of one month."""
    types = ", ".join(f"'{t}'" for t in TRAIN_TYPES)
    con.sql(f"""
        create or replace view {name} as
        select
            train_line_ride_id || '-'
                || regexp_extract(id, '-([0-9]+)-[0-9]+$', 1) as trip,
            train_type as tt,
            train_number,
            train_type || ' ' || train_number as train,
            train_line_station_num as k,
            eva,
            station_name as st,
            arrival_planned_time as ap,
            departure_planned_time as dp,
            date_diff('minute', arrival_planned_time, arrival_change_time)
                as arr_d,
            date_diff('minute', departure_planned_time, departure_change_time)
                as dep_d
        from '{parquet_path}'
        where train_type in ({types})
          and not coalesce(arrival_is_canceled, false)
          and not coalesce(departure_is_canceled, false)
    """)


def station_lookup(con, stations):
    """Coordinates for every station name that appears in the test month."""
    names = con.sql("select eva, any_value(st) as station_name "
                    "from test_stops group by 1").df()
    coords = add_coordinates(names, stations)
    return (coords.drop_duplicates("station_name")
            .set_index("station_name")[["lat", "lon"]])


def segment_stats(con, coords):
    """Average delay added between consecutive stops, per daypart."""
    segments = con.sql(f"""
        select a.st as von, b.st as nach,
               {daypart_sql('hour(a.dp)')} as daypart,
               count(*) as n,
               avg(b.arr_d - a.dep_d) as run_loss
        from test_stops a
        join test_stops b on a.trip = b.trip and b.k = a.k + 1
        where a.dep_d between -10 and {MAX_PLAUSIBLE_DELAY}
          and b.arr_d between -10 and {MAX_PLAUSIBLE_DELAY}
        group by 1, 2, 3
    """).df()
    segments = segments.join(coords.add_prefix("von_"), on="von")
    segments = segments.join(coords.add_prefix("nach_"), on="nach")
    return segments.dropna(subset=["von_lat", "nach_lat"])


def dwell_stats(con, coords):
    """Average delay added while standing at a station, per daypart."""
    dwell = con.sql(f"""
        select st, {daypart_sql('hour(dp)')} as daypart,
               count(*) as n, avg(dep_d - arr_d) as dwell_loss
        from test_stops
        where arr_d between -10 and {MAX_PLAUSIBLE_DELAY}
          and dep_d between -10 and {MAX_PLAUSIBLE_DELAY}
        group by 1, 2
    """).df()
    return dwell.join(coords, on="st").dropna(subset=["lat"])


def train_catalog(con, coords):
    """Most common stop sequence per train, with planned clock times."""
    catalog = con.sql("""
        with seq as (
            select trip, train, tt,
                   string_agg(st, '|' order by k) as stops
            from test_stops group by 1, 2, 3
        ),
        best as (
            select train, tt, stops, count(*) as n_trips,
                   row_number() over (partition by train
                                      order by count(*) desc) as rnk
            from seq group by 1, 2, 3
        ),
        example as (
            select b.train, b.tt, b.n_trips, min(s.trip) as trip
            from best b join seq s using (train, stops)
            where b.rnk = 1 and b.n_trips >= 8
            group by 1, 2, 3
        )
        select e.train, e.tt, e.n_trips, t.k, t.st,
               strftime(t.ap, '%H:%M') as arr_time,
               strftime(t.dp, '%H:%M') as dep_time,
               date_diff('minute', min(coalesce(t.dp, t.ap))
                         over (partition by e.train),
                         coalesce(t.ap, t.dp)) as minutes_from_first
        from example e join test_stops t on t.trip = e.trip
        order by e.train, t.k
    """).df()
    return catalog.join(coords, on="st")


def pair_table(con, view):
    """Origin/destination pairs along the same trip, used for modelling."""
    return con.sql(f"""
        select a.tt, a.st as origin, b.st as dest, a.dep_d,
               b.arr_d as target, b.k - a.k as n_stops,
               date_diff('minute', a.dp, b.ap) as plan_min,
               hour(a.dp) as hr, dayofweek(a.dp) as wd
        from {view} a
        join {view} b
          on a.trip = b.trip and b.k > a.k and b.k <= a.k + {MAX_STOPS_AHEAD}
        where a.dep_d between 0 and 180
          and b.arr_d between -10 and {MAX_PLAUSIBLE_DELAY}
          and a.dp is not null and b.ap is not null
    """).df()


def encode(frames, categories=None):
    """Turn station and train type columns into shared categoricals."""
    if categories is None:
        train = frames[0]
        categories = {"tt": sorted(train["tt"].unique())}
        for column in ("origin", "dest"):
            top = train[column].value_counts().index[:MAX_STATIONS]
            categories[column] = sorted(top) + ["Sonstige"]
    encoded = []
    for frame in frames:
        frame = frame.copy()
        for column, values in categories.items():
            known = frame[column].where(frame[column].isin(values), "Sonstige")
            frame[column] = pd.Categorical(known, categories=values)
        encoded.append(frame)
    return encoded, categories


def fit_quantile_models(train, features):
    """Fit one gradient boosting model per quantile."""
    sample = train.sample(min(len(train), TRAIN_SAMPLE), random_state=0)
    models = {}
    for name, quantile in QUANTILES.items():
        model = HistGradientBoostingRegressor(
            loss="quantile", quantile=quantile, max_iter=300,
            categorical_features="from_dtype", random_state=0)
        model.fit(sample[features], sample["target"])
        models[name] = model
    return models


def rules_of_thumb(test, train, with_delay):
    """Two simple baselines that only use what the model may use too."""
    keys = [train["origin"], train["dest"]]
    if with_delay:
        increment = (train["target"] - train["dep_d"]).groupby(
            keys, observed=True).median()
        usual = test.join(increment.rename("inc"),
                          on=["origin", "dest"])["inc"]
        return {
            "Verspätung bleibt gleich": test["dep_d"],
            "Verspätung + üblicher Zuwachs":
                test["dep_d"] + usual.fillna(increment.median()),
        }
    typical = train["target"].groupby(keys, observed=True).median()
    usual = test.join(typical.rename("typ"), on=["origin", "dest"])["typ"]
    return {
        "Zug ist pünktlich": pd.Series(0.0, index=test.index),
        "Üblicher Wert der Strecke": usual.fillna(typical.median()),
    }


def evaluate(models, test, train, features):
    """Compare the model with two rules of thumb on the test month."""
    pred = {name: m.predict(test[features]) for name, m in models.items()}
    rules = rules_of_thumb(test, train, with_delay="dep_d" in features)
    first_rule = next(iter(rules.values()))
    error = lambda p: float(np.mean(np.abs(test["target"] - p)))
    buckets = pd.cut(test["n_stops"], [0, 2, 5, 8, MAX_STOPS_AHEAD],
                     labels=["1–2", "3–5", "6–8", "9+"])
    by_distance = pd.DataFrame({
        "Halte": buckets,
        "Faustregel": np.abs(test["target"] - first_rule),
        "Modell": np.abs(test["target"] - pred["q50"]),
    }).groupby("Halte", observed=True).mean().round(2)
    return {
        "mae": {**{k: error(v) for k, v in rules.items()},
                "Modell": error(pred["q50"])},
        "coverage": float(np.mean((test["target"] >= pred["q10"])
                                  & (test["target"] <= pred["q90"]))),
        "band_width": float(np.mean(pred["q90"] - pred["q10"])),
        "by_distance": by_distance.reset_index().to_dict("records"),
        "n_test": int(len(test)),
    }


def first_departure_quantiles(con):
    """Typical departure delay at a train's first stop (for connections)."""
    columns = ", ".join(f"quantile_cont(dep_d, {q})" for q in QUANTILES.values())
    row = con.sql(f"""
        select {columns}
        from test_stops where k = 1 and dep_d between -10 and 180
    """).fetchall()[0]
    return dict(zip(QUANTILES, (float(v) for v in row)))


def is_up_to_date(out_dir, train_month, test_month):
    """True if the outputs exist and were built with the same months."""
    try:
        metrics = json.loads((out_dir / "metrics.json").read_text("utf-8"))
        bundle = joblib.load(out_dir / "models.joblib")
    except (OSError, ValueError, EOFError):
        return False
    return (metrics.get("train_month") == train_month
            and metrics.get("test_month") == test_month
            and "first_departure" in metrics
            and bundle.get("sklearn_version") == sklearn.__version__
            and all((out_dir / f).exists() for f in
                    ("segments.parquet", "dwell.parquet", "trains.parquet")))


def main():
    """Build all prototype files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-month", default="2026-09")
    parser.add_argument("--test-month", default="2026-10")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path,
                        default=Path("data/processed/prototype"))
    parser.add_argument("--force", action="store_true",
                        help="rebuild even if the outputs are up to date")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.force and is_up_to_date(args.out_dir, args.train_month,
                                        args.test_month):
        log.info("Prototype files are up to date, nothing to do")
        return

    stations = load_stations(download(STATIONS_URL,
                                      args.raw_dir / "db-stations.ndjson"))
    con = duckdb.connect()
    for view, month in (("train_stops", args.train_month),
                        ("test_stops", args.test_month)):
        parquet = download(DATA_URL.format(month=month),
                           args.raw_dir / f"data-{month}.parquet")
        create_stops_view(con, view, parquet)

    coords = station_lookup(con, stations)
    segment_stats(con, coords).to_parquet(args.out_dir / "segments.parquet")
    dwell_stats(con, coords).to_parquet(args.out_dir / "dwell.parquet")
    train_catalog(con, coords).to_parquet(args.out_dir / "trains.parquet")
    log.info("Wrote map and catalog files")

    (train, test), categories = encode([pair_table(con, "train_stops"),
                                        pair_table(con, "test_stops")])
    log.info("Pairs: %d train, %d test", len(train), len(test))
    base = ["tt", "origin", "dest", "n_stops", "plan_min", "hr", "wd"]
    bundle = {"categories": categories, "features": {}, "models": {},
              "sklearn_version": sklearn.__version__}
    metrics = {"first_departure": first_departure_quantiles(con)}
    for variant, features in (("mit_verspaetung", base + ["dep_d"]),
                              ("ohne_verspaetung", base)):
        start = time.time()
        models = fit_quantile_models(train, features)
        log.info("Trained %s in %.0fs", variant, time.time() - start)
        bundle["features"][variant] = features
        bundle["models"][variant] = models
        metrics[variant] = evaluate(models, test, train, features)
    metrics["train_month"] = args.train_month
    metrics["test_month"] = args.test_month
    joblib.dump(bundle, args.out_dir / "models.joblib", compress=3)
    (args.out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Done: %s", json.dumps(metrics["mit_verspaetung"]["mae"],
                                    ensure_ascii=False))


if __name__ == "__main__":
    main()
