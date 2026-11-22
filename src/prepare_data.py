"""Prepare aggregated delay data for the "Verspaetungswelle" map.

Downloads one month of Deutsche Bahn stop data (piebro/deutsche-bahn-data,
CC BY 4.0) and the station list with coordinates (db-stations, computed from
DB open data), then writes small CSV files that the map builder reads.

Usage:
    python src/prepare_data.py --month 2026-10 --day 2026-10-08
"""

import argparse
import json
import logging
import urllib.request
from pathlib import Path

import duckdb
import pandas as pd

DATA_URL = (
    "https://huggingface.co/datasets/piebro/deutsche-bahn-data/resolve/main/"
    "monthly_processed_data/data-{month}.parquet"
)
STATIONS_URL = "https://unpkg.com/db-stations@5.0.2/data.ndjson"

# Train types counted as long-distance traffic (Fernverkehr).
LONG_DISTANCE_TYPES = (
    "ICE", "IC", "EC", "ECE", "RJ", "RJX", "NJ", "FLX", "TGV", "EST", "WB",
)
# Delays above this are treated as data errors and dropped (minutes).
MAX_PLAUSIBLE_DELAY = 300
FRAME_MINUTES = 30
WINDOW_MINUTES = 60

log = logging.getLogger(__name__)


def download(url, target):
    """Download ``url`` to ``target`` unless the file already exists."""
    if target.exists():
        log.info("Using cached %s", target)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s", url)
    urllib.request.urlretrieve(url, target)
    return target


def load_stations(path):
    """Return a lookup table of station coordinates by EVA number and name."""
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            station = json.loads(line)
            location = station.get("location") or {}
            rows.append({
                "eva_key": station["id"].lstrip("0"),
                "db_name": station["name"],
                "lat": location.get("latitude"),
                "lon": location.get("longitude"),
            })
    return pd.DataFrame(rows).dropna(subset=["lat", "lon"])


def add_coordinates(frame, stations):
    """Attach coordinates, matching by EVA number first and by name second.

    S-Bahn platforms sometimes carry their own EVA number, so a name match
    catches stations like "Berlin Ostkreuz" that the ID lookup misses.
    """
    frame = frame.assign(eva_key=frame["eva"].str.lstrip("0"))
    by_id = stations.drop(columns="db_name")
    by_name = (stations.drop(columns="eva_key")
               .drop_duplicates("db_name")
               .rename(columns={"db_name": "station_name"}))
    merged = frame.merge(by_id, on="eva_key", how="left")
    missing = merged["lat"].isna()
    fallback = merged.loc[missing, ["station_name"]].merge(
        by_name, on="station_name", how="left")
    merged.loc[missing, ["lat", "lon"]] = fallback[["lat", "lon"]].to_numpy()
    unmatched = merged["lat"].isna().sum()
    if unmatched:
        log.warning("%d rows without coordinates are dropped", unmatched)
    return merged.dropna(subset=["lat", "lon"]).drop(columns="eva_key")


def create_view(con, parquet_path):
    """Register a cleaned view ``stops`` over the raw monthly file."""
    types = ", ".join(f"'{t}'" for t in LONG_DISTANCE_TYPES)
    con.sql(f"""
        create view stops as
        select
            eva,
            station_name,
            train_type,
            train_number,
            train_line_station_num as stop_index,
            coalesce(departure_planned_time, arrival_planned_time)
                as planned_time,
            greatest(delay_in_min, 0) as delay,
            coalesce(arrival_is_canceled, false)
                or coalesce(departure_is_canceled, false) as canceled,
            train_type in ({types}) as long_distance
        from '{parquet_path}'
        where delay_in_min is null or delay_in_min <= {MAX_PLAUSIBLE_DELAY}
    """)


def day_frames(con, day):
    """Aggregate long-distance departures per station in sliding windows.

    Each frame at time ``t`` covers departures planned in the hour before
    ``t``, which smooths the animation without hiding short peaks.
    """
    return con.sql(f"""
        with frames as (
            select unnest(generate_series(
                timestamp '{day} 05:00', timestamp '{day} 23:30',
                interval {FRAME_MINUTES} minute)) as frame_time
        )
        select
            f.frame_time,
            s.eva,
            any_value(s.station_name) as station_name,
            count(*) filter (where not s.canceled) as departures,
            avg(s.delay) filter (where not s.canceled) as avg_delay,
            avg(case when s.delay < 6 then 1.0 else 0.0 end)
                filter (where not s.canceled) as punctual_share,
            count(*) filter (where s.canceled) as canceled
        from frames f
        join stops s
          on s.planned_time > f.frame_time - interval {WINDOW_MINUTES} minute
         and s.planned_time <= f.frame_time
        where s.long_distance
        group by 1, 2
        having count(*) filter (where not s.canceled) > 0
        order by 1, 2
    """).df()


def route_profile(con):
    """Average ICE delay by position of the stop along the route."""
    return con.sql("""
        select stop_index, count(*) as stops, avg(delay) as avg_delay
        from stops
        where train_type = 'ICE' and not canceled and stop_index <= 20
        group by 1 order by 1
    """).df()


def day_timeline(con, day):
    """National long-distance punctuality per frame for the chosen day."""
    return con.sql(f"""
        select
            time_bucket(interval {FRAME_MINUTES} minute, planned_time)
                as frame_time,
            avg(case when delay < 6 then 1.0 else 0.0 end)
                filter (where not canceled) as punctual_share,
            avg(case when canceled then 1.0 else 0.0 end) as canceled_share
        from stops
        where long_distance and cast(planned_time as date) = date '{day}'
        group by 1 order by 1
    """).df()


def main():
    """Parse arguments, download the inputs and write the processed CSVs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", default="2026-10")
    parser.add_argument("--day", default="2026-10-08")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path,
                        default=Path("data/processed"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parquet = download(DATA_URL.format(month=args.month),
                       args.raw_dir / f"data-{args.month}.parquet")
    stations = load_stations(download(STATIONS_URL,
                                      args.raw_dir / "db-stations.ndjson"))

    con = duckdb.connect()
    create_view(con, parquet)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    frames = add_coordinates(day_frames(con, args.day), stations)
    frames.to_csv(args.out_dir / "day_frames.csv", index=False)
    route_profile(con).to_csv(args.out_dir / "route_profile.csv", index=False)
    day_timeline(con, args.day).to_csv(args.out_dir / "day_timeline.csv",
                                       index=False)
    log.info("Wrote %d station frames for %s to %s",
             len(frames), args.day, args.out_dir)


if __name__ == "__main__":
    main()
