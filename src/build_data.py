"""Precompute everything the demonstrator needs.

The demonstrator answers one question: where in the long-distance network
does delay arise, and when? It does not predict anything. All numbers are
averages over past trips.

The central measure is the *gain* on a section: the arrival delay at a stop
minus the departure delay at the previous stop of the same trip. It shows
how much delay was added between two stops, independent of how much the
train already brought along.

Outputs in ``data/processed/app`` (small files, read by the app):

- ``stations.parquet``: stations with coordinates and the mean dwell gain
- ``sections.parquet``: per directed section, day group and time band the
  mean gain and related numbers
- ``weekly.parquet``: mean gain per directed section and calendar week
- ``monthly.parquet``: mean gain per directed section and month
- ``catalog.parquet``: typical stop list of each train with planned times
- ``profile.parquet``: per train, stop and day group the mean delays
- ``runs.parquet``: one row per trip and section, ``trips.parquet``: one row
  per trip and stop. From these two the app recalculates the tables above
  for any chosen period, with the same functions (see ``open_period``)
- ``daily.parquet``: number of recorded stops per day (data gaps)
- ``report.json``: data counts and worked examples for the method page

Raw monthly files are large (about 360 MB each) because they hold every
train in Germany. Right after download, each month is cut down to the
long-distance trains and the columns used here and kept in ``data/fern``
(about 6 MB per month). The raw file is then deleted unless ``--keep-raw``
is given. The cut-down files are the saved state of the data: everything
else can be rebuilt from them, even if the source disappears.

Usage:
    python src/build_data.py                      # December 2025 to November 2026
    python src/build_data.py --months 2026-08 2026-09
"""

import argparse
import json
import logging
import time
import urllib.request
from pathlib import Path

import duckdb
import pandas as pd

DATA_URL = ("https://huggingface.co/datasets/piebro/deutsche-bahn-data/"
            "resolve/main/monthly_processed_data/data-{month}.parquet")
STATIONS_URL = "https://unpkg.com/db-stations@5.0.2/data.ndjson"
TRAIN_TYPES = ("ICE", "IC", "EC", "ECE")
# One full year, so that seasons are covered. The source has the whole
# network from November 2025 on; December 2026 is not published yet.
DEFAULT_MONTHS = ("2025-12", "2026-01", "2026-02", "2026-03", "2026-04",
                  "2026-05", "2026-06", "2026-07", "2026-08", "2026-09",
                  "2026-10", "2026-11")
# Columns of the source that we use; the other ten are dropped.
KEEP_COLUMNS = ("train_line_ride_id", "id", "time", "train_type",
                "train_number", "train_line_station_num", "station_name",
                "eva", "arrival_planned_time", "arrival_change_time",
                "departure_planned_time", "departure_change_time",
                "arrival_is_canceled", "departure_is_canceled")
# Delays outside this range are treated as data errors (minutes).
MIN_PLAUSIBLE_DELAY, MAX_PLAUSIBLE_DELAY = -60, 300
# Planned running time of a section must lie in this range (minutes).
MIN_RUN, MAX_RUN = 1, 600
DAY_GROUPS = {"werktags": (1, 2, 3, 4, 5), "wochenende": (6, 7)}
# Time bands by planned departure hour at the first stop of the section.
BANDS = {"morgens": (5, 9), "tagsueber": (9, 16), "abends": (16, 20),
         "nachts": (20, 29)}
EXAMPLE_SECTION = ("Frankfurt (Main) Hbf", "Mannheim Hbf")

log = logging.getLogger(__name__)


# Loading ------------------------------------------------------------------

def download(url, target):
    """Download a file unless it is already there."""
    if target.exists():
        log.info("Using cached %s", target)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    log.info("Downloading %s", url)
    urllib.request.urlretrieve(url, part)
    part.rename(target)
    return target


def extract(month, raw_dir, fern_dir, keep_raw=False):
    """Cut one month down to long-distance trains and used columns.

    Returns the path of the small file. Also stores how many rows the
    full month had, for the data report.
    """
    target = fern_dir / f"fern-{month}.parquet"
    info = fern_dir / f"fern-{month}.json"
    if target.exists() and info.exists():
        return target
    fern_dir.mkdir(parents=True, exist_ok=True)
    raw = raw_dir / f"data-{month}.parquet"
    fresh = not raw.exists()
    download(DATA_URL.format(month=month), raw)
    types = ", ".join(f"'{t}'" for t in TRAIN_TYPES)
    cols = ", ".join(KEEP_COLUMNS)
    con = duckdb.connect()
    part = target.with_suffix(".part")
    con.sql(f"""
        copy (select {cols} from '{raw}' where train_type in ({types}))
        to '{part}' (format parquet, compression zstd)
    """)
    rows_all = con.sql(f"select count(*) from '{raw}'").fetchall()[0][0]
    rows_fern = con.sql(
        f"select count(*) from read_parquet('{part}')").fetchall()[0][0]
    part.rename(target)
    info.write_text(json.dumps({"month": month, "rows_all": int(rows_all),
                                "rows_fern": int(rows_fern),
                                "source": DATA_URL.format(month=month)}),
                    encoding="utf-8")
    log.info("%s: %d of %d rows kept (%.1f MB)", month, rows_fern, rows_all,
             target.stat().st_size / 1e6)
    if fresh and not keep_raw:
        raw.unlink()
    return target


def load_stops(con, files):
    """One row per stop of a long-distance trip, delays cleaned.

    A trip that runs over midnight at the end of a month appears in two
    monthly files; we keep each stop once and assign the trip to the day on
    which it started.
    """
    types = ", ".join(f"'{t}'" for t in TRAIN_TYPES)
    union = " union all ".join(
        f"select {', '.join(KEEP_COLUMNS)} from '{path}' "
        f"where train_type in ({types})"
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
            eva,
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
        select trip, tt, train, k, st, eva, ap, dp, arr_x, dep_x,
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


def band_case(column):
    """SQL CASE that turns an hour into the name of its time band."""
    parts = []
    for name, (lo, hi) in BANDS.items():
        if hi > 24:
            parts.append(f"when {column} >= {lo} or {column} < {hi - 24} "
                         f"then '{name}'")
        else:
            parts.append(f"when {column} >= {lo} and {column} < {hi} "
                         f"then '{name}'")
    return "case " + " ".join(parts) + " end"


def group_case(column):
    """SQL CASE that turns an ISO weekday into its day group."""
    return (f"case when {column} in (6, 7) then 'wochenende' "
            f"else 'werktags' end")


# Data quality -------------------------------------------------------------

def data_report(con, files, months):
    """Counts per month that the method page shows."""
    rows = []
    for month, path in zip(months, files):
        all_rows = json.loads(Path(path).with_suffix(".json")
                              .read_text("utf-8"))["rows_all"]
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


# Stations -----------------------------------------------------------------

def stations(con, stations_file):
    """Every station with a long-distance stop, with coordinates.

    Matching by EVA number first and by name second, like the DB station
    list. Stations without coordinates are reported and left out of the
    map, not out of the numbers.
    """
    rows = []
    with open(stations_file, encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            loc = item.get("location") or {}
            if loc.get("latitude") is None:
                continue
            rows.append({"eva_key": item["id"].lstrip("0"),
                         "db_name": item["name"],
                         "lat": loc["latitude"], "lon": loc["longitude"]})
    ref = pd.DataFrame(rows)
    ours = con.sql("""
        select st, mode(eva) as eva, count(*) as n_stops,
               count(distinct trip) as n_trips,
               avg(dep_d - arr_d) as dwell_gain,
               count(dep_d - arr_d) as n_dwell
        from stops group by st
    """).df()
    ours["eva_key"] = ours["eva"].fillna("").str.lstrip("0")
    merged = ours.merge(ref.drop(columns="db_name"), on="eva_key", how="left")
    missing = merged["lat"].isna()
    by_name = ref.drop_duplicates("db_name").set_index("db_name")
    merged.loc[missing, "lat"] = merged.loc[missing, "st"].map(by_name["lat"])
    merged.loc[missing, "lon"] = merged.loc[missing, "st"].map(by_name["lon"])
    return merged.drop(columns=["eva_key"])


# Sections -----------------------------------------------------------------

def section_rows(con):
    """One row per trip and section between two consecutive stops."""
    con.sql(f"""
        create or replace table seg as
        with s as (
            select trip, train, day, wd, st as nach, arr_d,
                lag(st) over w as von,
                lag(dep_d) over w as dep_von,
                lag(dp) over w as dp_von,
                ap
            from stops
            window w as (partition by trip order by k)
        )
        select trip, train, day, von, nach, dep_von, arr_d as arr_nach,
            arr_d - dep_von as gain,
            date_diff('minute', dp_von, ap) as plan_min,
            strftime(dp_von, '%H:%M') as dep_time,
            {group_case('wd')} as grp,
            {band_case('hour(dp_von)')} as band
        from s
        where von is not null and von <> nach
          and arr_d is not null and dep_von is not null
          and date_diff('minute', dp_von, ap) between {MIN_RUN} and {MAX_RUN}
    """)


def sections(con):
    """Mean gain per directed section, for every day group and time band.

    ``grp`` and ``band`` are 'alle' where the rows are not split.
    """
    return con.sql("""
        select von, nach,
            coalesce(grp, 'alle') as grp, coalesce(band, 'alle') as band,
            count(*) as n,
            count(distinct day) as n_days,
            avg(gain) as gain,
            median(gain) as gain_median,
            avg((gain >= 5)::int) as share_plus5,
            avg((gain <= -2)::int) as share_minus2,
            median(plan_min) as plan_min,
            avg(dep_von) as dep_von,
            avg(arr_nach) as arr_nach
        from seg
        group by grouping sets ((von, nach), (von, nach, grp),
                                (von, nach, band), (von, nach, grp, band))
    """).df()


def weekly(con):
    """Mean gain per directed section and calendar week, over all trains."""
    return con.sql("""
        select von, nach, date_trunc('week', day) as week,
               count(*) as n, avg(gain) as gain
        from seg group by 1, 2, 3
    """).df()


def monthly(con, months):
    """Mean gain per directed section and month, over all trains.

    Trips that started on the last evening before the first month (they
    appear in its file because they run past midnight) are left out.
    """
    wanted = ", ".join(f"'{m}'" for m in months)
    return con.sql(f"""
        select von, nach, strftime(day, '%Y-%m') as month,
               count(*) as n, avg(gain) as gain,
               avg((gain >= 5)::int) as share_plus5
        from seg where strftime(day, '%Y-%m') in ({wanted})
        group by 1, 2, 3
    """).df()


def example_trip(con, von, nach):
    """A real trip on the example section whose gain is close to the mean.

    Used on the method page to show the calculation step by step.
    """
    row = con.sql(f"""
        with m as (select avg(gain) as mean from seg
                   where von = '{von}' and nach = '{nach}')
        select s.train, s.day, s.dep_time, s.dep_von, s.arr_nach, s.gain,
               s.plan_min
        from seg s, m
        where s.von = '{von}' and s.nach = '{nach}' and s.dep_von >= 8
        order by abs(s.gain - round(m.mean)), s.day
        limit 1
    """).df()
    if row.empty:
        return None
    item = row.iloc[0].to_dict()
    item["day"] = str(item["day"])[:10]
    return {k: (v.item() if hasattr(v, "item") else v)
            for k, v in item.items()}


# Trains -------------------------------------------------------------------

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
               strftime(t.dp, '%H:%M') as dep_time
        from example e join stops t on t.trip = e.trip
        order by e.train, t.k
    """).df()


def profile(con):
    """Mean delays per train, stop and day group.

    ``run_gain`` is the delay added on the way to this stop, ``dwell_gain``
    the delay added while standing here, ``dep_mean`` and ``arr_mean`` the
    mean departure and arrival delay.
    """
    return con.sql(f"""
        with s as (
            select *, {group_case('wd')} as grp,
                arr_d - lag(dep_d) over (partition by trip order by k)
                    as run_gain,
                dep_d - arr_d as dwell_gain
            from stops
        )
        select train, st, coalesce(grp, 'alle') as grp,
            count(distinct trip) as n_planned,
            count(coalesce(arr_d, dep_d)) as n,
            avg((arr_x or (ap is null and dep_x))::int) as cancel_share,
            avg(arr_d) as arr_mean, avg(dep_d) as dep_mean,
            avg(run_gain) as run_gain, count(run_gain) as n_run,
            avg(dwell_gain) as dwell_gain, count(dwell_gain) as n_dwell
        from s
        group by grouping sets ((train, st), (train, st, grp))
    """).df()


# Free choice of period ----------------------------------------------------

def write_trips(con, out):
    """Save the single trips, sorted so that short periods and single
    sections are quick to read."""
    con.sql(f"""
        copy (select cast(day as date) as day, von, nach, grp, band,
                     gain::smallint as gain, dep_von::smallint as dep_von,
                     arr_nach::smallint as arr_nach,
                     plan_min::smallint as plan_min
              from seg order by von, nach, day)
        to '{out / "runs.parquet"}' (format parquet, compression zstd)
    """)
    con.sql(f"""
        copy (select trip, train, st, cast(day as date) as day,
                     wd::tinyint as wd, k, arr_d::smallint as arr_d,
                     dep_d::smallint as dep_d, arr_x, dep_x,
                     ap is not null as has_arr
              from stops order by train, st, day)
        to '{out / "trips.parquet"}' (format parquet, compression zstd)
    """)


def open_period(out, start, end, group="alle", band="alle"):
    """Connection whose ``seg`` and ``stops`` hold only one period.

    ``start`` and ``end`` are dates, both included. ``sections``,
    ``weekly``, ``monthly`` and ``profile`` work on it exactly as they do
    on the whole year. ``group`` and ``band`` restrict ``seg`` further.
    """
    con = duckdb.connect()
    days = f"day between date '{start}' and date '{end}'"
    more = "" if group == "alle" else f" and grp = '{group}'"
    more += "" if band == "alle" else f" and band = '{band}'"
    con.sql(f"""create view seg as select * from '{out / "runs.parquet"}'
                where {days}{more}""")
    con.sql(f"""create view stops as
                select *, case when has_arr then true end as ap
                from '{out / "trips.parquet"}' where {days}""")
    return con


# Main ---------------------------------------------------------------------

def main():
    """Build all files for the app."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", nargs="+", default=list(DEFAULT_MONTHS))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path,
                        default=Path("data/processed/app"))
    parser.add_argument("--fern-dir", type=Path, default=Path("data/fern"))
    parser.add_argument("--keep-raw", action="store_true",
                        help="keep the full monthly files after cutting")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    months = sorted(args.months)
    out = args.out_dir
    report_file = out / "report.json"
    if report_file.exists() and not args.force:
        old = json.loads(report_file.read_text("utf-8"))
        if old.get("months") == months and old.get("kind") == "netz" \
                and (out / "trips.parquet").exists():
            log.info("Outputs are up to date, nothing to do")
            return
    out.mkdir(parents=True, exist_ok=True)
    for stale in ("model.joblib",):
        (out / stale).unlink(missing_ok=True)

    files = [extract(m, args.raw_dir, args.fern_dir, args.keep_raw)
             for m in months]
    stations_file = download(STATIONS_URL, args.raw_dir / "db-stations.ndjson")
    con = duckdb.connect()
    start = time.time()
    load_stops(con, files)
    section_rows(con)
    log.info("Loaded stops and sections in %.0fs", time.time() - start)

    report = {"kind": "netz", "months": months,
              "train_types": list(TRAIN_TYPES),
              "plausible": [MIN_PLAUSIBLE_DELAY, MAX_PLAUSIBLE_DELAY],
              "run_range": [MIN_RUN, MAX_RUN],
              "bands": {k: list(v) for k, v in BANDS.items()},
              "data": data_report(con, files, months)}
    daily = daily_counts(con, months)
    daily.to_parquet(out / "daily.parquet")
    report["n_days"] = int(len(daily))

    st_table = stations(con, stations_file)
    st_table.to_parquet(out / "stations.parquet")
    report["stations"] = {
        "all": int(len(st_table)),
        "without_coords": sorted(st_table.loc[st_table["lat"].isna(),
                                              "st"].tolist()),
    }

    sec = sections(con)
    sec.to_parquet(out / "sections.parquet")
    weekly(con).to_parquet(out / "weekly.parquet")
    monthly(con, months).to_parquet(out / "monthly.parquet")
    write_trips(con, out)
    cat = catalog(con)
    cat.to_parquet(out / "catalog.parquet")
    prof = profile(con)
    prof[prof["train"].isin(cat["train"])].to_parquet(out / "profile.parquet")

    counts = con.sql("""
        with p as (
            select st, lag(st) over (partition by trip order by k) as prev
            from stops
        )
        select count(prev), (select count(*) from seg),
               count(*) filter (where st = prev)
        from p
    """).fetchall()[0]
    report["sections"] = {
        "pairs_all": int(counts[0]), "pairs_used": int(counts[1]),
        "same_name": int(counts[2]),
        "directed": int(((sec["grp"] == "alle")
                         & (sec["band"] == "alle")).sum()),
    }
    report["example_trip"] = example_trip(con, *EXAMPLE_SECTION)
    report["example_section"] = list(EXAMPLE_SECTION)
    report["n_trains"] = int(cat["train"].nunique())
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                      default=str), encoding="utf-8")
    log.info("Done in %.0fs: %d sections, %d trains", time.time() - start,
             report["sections"]["directed"], report["n_trains"])


if __name__ == "__main__":
    main()
