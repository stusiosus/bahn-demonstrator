"""Data loading and small calculations. No Streamlit layout code here."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
import build_data  # noqa: E402  (same calculation for year and period)

DATA_DIR = ROOT / "data" / "processed" / "app"
MIN_TRIPS = 30
# A section counts as "regular" when it was served on at least this share
# of all days. Rarer sections are often detours during construction work.
REGULAR_SHARE = 0.5
GROUPS = {"alle": "Alle Tage", "werktags": "Mo–Fr", "wochenende": "Sa/So"}
BANDS = {"alle": "Ganzer Tag", "morgens": "Morgens (5–9 Uhr)",
         "tagsueber": "Tagsüber (9–16 Uhr)",
         "abends": "Feierabend (16–20 Uhr)",
         "nachts": "Abends/Nachts (20–5 Uhr)"}
METRICS = {"gain": "Minuten je Abschnitt", "per_hour": "Minuten je Stunde Fahrt"}
MONTHS = {"01": "Januar", "02": "Februar", "03": "März", "04": "April",
          "05": "Mai", "06": "Juni", "07": "Juli", "08": "August",
          "09": "September", "10": "Oktober", "11": "November",
          "12": "Dezember"}


# Loading ------------------------------------------------------------------

def data_ready():
    """True once ``src/build_data.py`` has written its files."""
    report = DATA_DIR / "report.json"
    if not report.exists() or not (DATA_DIR / "trips.parquet").exists():
        return False
    return json.loads(report.read_text("utf-8")).get("kind") == "netz"


@st.cache_data
def load_tables():
    """Small precomputed tables, read once per server process."""
    tables = {name: pd.read_parquet(DATA_DIR / f"{name}.parquet")
              for name in ("stations", "sections", "weekly", "monthly",
                           "catalog", "profile", "daily")}
    tables["report"] = json.loads((DATA_DIR / "report.json")
                                  .read_text("utf-8"))
    tables["days"] = (first_day(tables), last_day(tables))
    _finish(tables)
    return tables


def _finish(tables):
    """Add minutes per hour and mark the regularly served sections."""
    sec = tables["sections"]
    sec["per_hour"] = sec["gain"] / (sec["plan_min"] / 60)
    days = tables["report"]["n_days"]
    whole = sec[(sec["grp"] == "alle") & (sec["band"] == "alle")]
    regular = whole.loc[whole["n_days"] >= REGULAR_SHARE * days,
                        ["von", "nach"]]
    keys = set(zip(regular["von"], regular["nach"]))
    sec["regular"] = [k in keys for k in zip(sec["von"], sec["nach"])]


# Period -------------------------------------------------------------------

def first_day(tables):
    """First day of the data."""
    return pd.Timestamp(tables["daily"]["day"].min()).date()


def last_day(tables):
    """Last day of the data."""
    return pd.Timestamp(tables["daily"]["day"].max()).date()


def months_between(months, start, end):
    """The months of the data that the period touches."""
    return [m for m in months if f"{start:%Y-%m}" <= m <= f"{end:%Y-%m}"]


def _open(start, end, group="alle", band="alle"):
    """Single trips of a period. The precomputed year also holds the few
    trips that began on the evening before the first day; include them
    when the whole year is chosen, so that all counts agree."""
    if (start, end) == load_tables()["days"]:
        start -= pd.Timedelta(days=1)
    return build_data.open_period(DATA_DIR, start, end, group, band)


@st.cache_data(max_entries=12, show_spinner="Rechne den Zeitraum …")
def period_tables(start, end):
    """All tables for the trips that began between two days.

    The whole year is read from the precomputed files. Any other period is
    calculated from the single trips with the functions that also made
    those files. Stations and stop lists always come from the whole year.
    """
    tables = dict(load_tables())
    if (start, end) == tables["days"]:
        return tables
    months = months_between(tables["report"]["months"], start, end)
    con = _open(start, end)
    tables["sections"] = build_data.sections(con)
    tables["weekly"] = build_data.weekly(con)
    tables["monthly"] = build_data.monthly(con, months)
    prof = build_data.profile(con)
    known = tables["catalog"]["train"].unique()
    tables["profile"] = prof[prof["train"].isin(known)]
    days = pd.to_datetime(tables["daily"]["day"]).dt.date
    tables["report"] = {**tables["report"], "months": months,
                        "n_days": int(days.between(start, end).sum())}
    tables["days"] = (start, end)
    _finish(tables)
    return tables


@st.cache_data(max_entries=24, show_spinner="Rechne die Monate …")
def film_months(start, end, group, band):
    """Mean gain per section and month for the month film."""
    months = months_between(load_tables()["report"]["months"], start, end)
    con = _open(start, end, group, band)
    return build_data.monthly(con, months)


@st.cache_data(max_entries=200)
def section_gains(von, nach, start, end, group, band):
    """How many trips gained how many minutes on one section."""
    con = _open(start, end, group, band)
    return con.execute("""
        select gain::int as gain, count(*) as n from seg
        where von = ? and nach = ? group by 1 order by 1
    """, [von, nach]).df()


@st.cache_data(max_entries=200)
def way_gains(trains, origin, goal, start, end, group):
    """How many trips of these trains gained how many minutes between
    leaving ``origin`` and arriving at ``goal``."""
    con = _open(start, end)
    days = {"alle": "", "werktags": "and a.wd <= 5",
            "wochenende": "and a.wd >= 6"}[group]
    return con.execute(f"""
        select (b.arr_d - a.dep_d)::int as gain, count(*) as n
        from stops a join stops b using (trip)
        where a.st = ? and b.st = ? and a.k < b.k {days}
          and a.train in (select unnest(?::varchar[]))
          and b.arr_d is not null and a.dep_d is not null
        group by 1 order by 1
    """, [origin, goal, list(trains)]).df()


# Formatting ---------------------------------------------------------------

def month_name(month):
    """'2026-08' -> 'August 2026'."""
    year, number = month.split("-")
    return f"{MONTHS[number]} {year}"


def period(report):
    """'August bis November 2026', 'Dezember 2025 bis November 2026'."""
    first, last = report["months"][0], report["months"][-1]
    start = month_name(first)
    if first[:4] == last[:4]:
        start = start.split()[0]
    return f"{start} bis {month_name(last)}"


def de(number, digits=1):
    """German number format: 1.234,5."""
    return f"{number:,.{digits}f}".replace(",", " ").replace(".", ",") \
        .replace(" ", ".")


def signed(number, digits=1):
    """+1,2 / −0,4 with a real minus sign."""
    text = de(abs(number), digits)
    return ("+" if number >= 0 else "−") + text


def percent(share, digits=0):
    """0.734 -> '73 %'."""
    return f"{de(100 * share, digits)} %"


# Network ------------------------------------------------------------------

SHORT_MONTHS = {"01": "Jan", "02": "Feb", "03": "Mär", "04": "Apr",
                "05": "Mai", "06": "Jun", "07": "Jul", "08": "Aug",
                "09": "Sep", "10": "Okt", "11": "Nov", "12": "Dez"}


def month_labels(months, start, end):
    """Short month names; months that the period only partly covers say
    which days: 'ab 15.6.26'. Short, so that they fit under the slider."""
    labels = []
    for month in months:
        label = month_short(month)
        head = start.day > 1 and month == f"{start:%Y-%m}"
        tail = (month == f"{end:%Y-%m}"
                and end.day < pd.Period(month).days_in_month)
        rest = f"{int(month[5:])}.{month[2:4]}"
        if head and tail:
            label = f"{start.day}.–{end.day}.{rest}"
        elif head:
            label = f"ab {start.day}.{rest}"
        elif tail:
            label = f"bis {end.day}.{rest}"
        labels.append(label)
    return labels


def month_short(month):
    """'2026-03' -> 'Mär 2026'."""
    year, number = month.split("-")
    return f"{SHORT_MONTHS[number]} {year}"


def month_rows(tables, monthly, month):
    """Directed sections in one month, from the output of ``film_months``.

    Planned run time and whether a section is served regularly come from
    the whole chosen period, so that a section keeps its line width and does not
    count as a detour just because it was quiet in one month.
    """
    sec = tables["sections"]
    whole = sec[(sec["grp"] == "alle") & (sec["band"] == "alle")]
    rows = monthly
    rows = rows[rows["month"] == month].merge(
        whole[["von", "nach", "plan_min", "regular", "n_days"]],
        on=["von", "nach"])
    rows["per_hour"] = rows["gain"] / (rows["plan_min"] / 60)
    return rows.reset_index(drop=True)


# A month is marked as a possible construction site on a section when
# either much more delay was added than in its usual month, or far fewer
# trains ran than usual (closure or detour).
SITE_JUMP = 5.0         # minutes above the section's median month
SITE_FEW = 0.25         # trips below this share of the usual month
SITE_BUSY = 300         # ... only on sections with this many trips a month


def site_flags(tables):
    """Possible construction sites: one row per section and month.

    Only sections that are served all year (regular, enough trips) are
    checked. The usual month is the median over the twelve months, so one
    bad month does not hide itself. ``kind`` is "late" (much more delay)
    or "few" (far fewer trains).
    """
    sec = tables["sections"]
    whole = sec[(sec["grp"] == "alle") & (sec["band"] == "alle")
                & sec["regular"] & (sec["n"] >= 12 * MIN_TRIPS)]
    months = tables["report"]["months"]
    keys = whole[["von", "nach"]].merge(pd.DataFrame({"month": months}),
                                        how="cross")
    rows = keys.merge(tables["monthly"], on=["von", "nach", "month"],
                      how="left").fillna({"n": 0})
    by = rows.groupby(["von", "nach"])
    rows["usual_n"] = by["n"].transform("median")
    enough = rows["n"] >= MIN_TRIPS
    rows["usual_gain"] = rows["gain"].where(enough).groupby(
        [rows["von"], rows["nach"]]).transform("median")
    late = enough & (rows["gain"] - rows["usual_gain"] >= SITE_JUMP)
    few = (rows["usual_n"] >= SITE_BUSY) & (rows["n"] < SITE_FEW
                                            * rows["usual_n"])
    rows["kind"] = np.where(late, "late", np.where(few, "few", ""))
    return rows[rows["kind"] != ""].reset_index(drop=True)


def site_text(row):
    """One line for the hover text and tables."""
    if row["kind"] == "late":
        return (f"{signed(row['gain'])} Min. statt sonst "
                f"{signed(row['usual_gain'])} Min. ({de(row['n'], 0)} Fahrten)")
    return (f"nur {de(row['n'], 0)} statt sonst rund "
            f"{de(row['usual_n'], 0)} Fahrten")


def sites_for_map(flags, month, stations):
    """Construction signs of one month: one per section, both directions
    together, placed in the middle of the line."""
    rows = flags[flags["month"] == month].copy()
    cols = ["lat", "lon", "hover", "lat_a", "lon_a", "lat_b", "lon_b"]
    if rows.empty:
        return pd.DataFrame(columns=cols)
    rows["a"] = rows[["von", "nach"]].min(axis=1)
    rows["b"] = rows[["von", "nach"]].max(axis=1)
    rows["line"] = rows["von"] + " → " + rows["nach"] + ": " + rows.apply(
        site_text, axis=1)
    sites = rows.groupby(["a", "b"])["line"].agg("<br>".join).reset_index()
    coords = stations.set_index("st")[["lat", "lon"]]
    for end in ("a", "b"):
        sites[f"lat_{end}"] = sites[end].map(coords["lat"])
        sites[f"lon_{end}"] = sites[end].map(coords["lon"])
    sites["lat"] = (sites["lat_a"] + sites["lat_b"]) / 2
    sites["lon"] = (sites["lon_a"] + sites["lon_b"]) / 2
    sites["hover"] = ("<b>Mögliche Baustelle</b><br>" + sites["line"]
                      + "<br><i>Ursache steht nicht in den Daten</i>")
    return sites.dropna(subset=["lat_a", "lat_b"])[cols]


def sections_for(sections, group, band):
    """Directed sections for one day group and time band."""
    rows = sections[(sections["grp"] == group) & (sections["band"] == band)]
    return rows.reset_index(drop=True)


def undirected(rows, stations):
    """Merge both directions of a section into one line for the map.

    Means are weighted by the number of trips; the numbers per direction
    stay available for the hover text.
    """
    if rows.empty:  # e.g. a month without trips on a connection
        return pd.DataFrame(columns=[
            "a", "b", "n", "regular", "labels", "gain", "plan_min",
            "per_hour", "lat_a", "lon_a", "lat_b", "lon_b"])
    rows = rows.copy()
    swap = rows["von"] > rows["nach"]
    rows["a"] = np.where(swap, rows["nach"], rows["von"])
    rows["b"] = np.where(swap, rows["von"], rows["nach"])
    rows["w_gain"] = rows["gain"] * rows["n"]
    rows["w_plan"] = rows["plan_min"] * rows["n"]
    rows["label"] = (rows["von"] + " → " + rows["nach"] + ": "
                     + rows["gain"].map(signed) + " Min. ("
                     + rows["n"].map(lambda n: de(n, 0)) + " Fahrten)")
    net = rows.groupby(["a", "b"]).agg(
        n=("n", "sum"), w_gain=("w_gain", "sum"), w_plan=("w_plan", "sum"),
        regular=("regular", "max"), labels=("label", "<br>".join)
    ).reset_index()
    net["gain"] = net["w_gain"] / net["n"]
    net["plan_min"] = net["w_plan"] / net["n"]
    net["per_hour"] = net["gain"] / (net["plan_min"] / 60)
    coords = stations.set_index("st")[["lat", "lon"]]
    for end in ("a", "b"):
        net[f"lat_{end}"] = net[end].map(coords["lat"])
        net[f"lon_{end}"] = net[end].map(coords["lon"])
    return net.dropna(subset=["lat_a", "lat_b"]).drop(
        columns=["w_gain", "w_plan"])


def ranking(rows, metric, regular=True, top=10):
    """The directed sections with the largest gain."""
    rows = rows[(rows["n"] >= MIN_TRIPS) & (rows["regular"] == regular)]
    return rows.sort_values(metric, ascending=False).head(top)


# Connections --------------------------------------------------------------

def stations_served(catalog):
    """All stations that appear in a train's stop list, sorted."""
    return sorted(catalog["st"].unique())


def destinations(catalog, origin):
    """Stations reachable from ``origin`` without changing trains."""
    at = catalog.loc[catalog["st"] == origin, ["train", "pos"]]
    later = catalog.merge(at, on="train", suffixes=("", "_o"))
    return sorted(later.loc[later["pos"] > later["pos_o"], "st"].unique())


def direct_trains(catalog, profile, origin, goal, group):
    """All trains that stop at ``origin`` and later at ``goal``.

    For each train: planned times, number of trips, mean delay when it
    leaves ``origin``, mean delay when it arrives at ``goal`` and the
    difference (what is added on the way).
    """
    a = catalog[catalog["st"] == origin][["train", "pos", "dep_time"]]
    b = catalog[catalog["st"] == goal][["train", "pos", "arr_time"]]
    both = a.merge(b, on="train", suffixes=("_a", "_b"))
    both = both[both["pos_a"] < both["pos_b"]]
    prof = profile[profile["grp"] == group].set_index(["train", "st"])
    rows = []
    for item in both.itertuples():
        start = prof.loc[(item.train, origin)] \
            if (item.train, origin) in prof.index else None
        end = prof.loc[(item.train, goal)] \
            if (item.train, goal) in prof.index else None
        if start is None or end is None:
            continue
        rows.append({
            "train": item.train, "ab": item.dep_time, "an": item.arr_time,
            "pos_a": item.pos_a, "pos_b": item.pos_b,
            "n": int(min(start["n"], end["n"])),
            "dep_mean": start["dep_mean"], "arr_mean": end["arr_mean"],
            "added": end["arr_mean"] - start["dep_mean"],
        })
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    # In a short period a train may not have run, or lack a measured value.
    frame = frame[(frame["n"] > 0) & frame["added"].notna()]
    return frame.sort_values("ab").reset_index(drop=True)


# Two trains run "the same way" when every stop of one lies within this many
# kilometres of the other's line, and the other way round. Skipping
# Siegburg or stopping in Köln Messe/Deutz instead of Köln Hbf stays the
# same way; via Würzburg instead of Stuttgart does not.
CORRIDOR_KM = 10
# A stop belongs to a way when trains with at least this share of its
# trips stop there. Stops only a few trains make are skipped.
KEY_SHARE = 0.75
BAND_HOURS = {"morgens": (5, 9), "tagsueber": (9, 16), "abends": (16, 20),
              "nachts": (20, 29)}


def in_band(time, band):
    """True if a planned time like '06:20' lies in the time band."""
    if band == "alle":
        return True
    hour = int(time[:2])
    lo, hi = BAND_HOURS[band]
    return lo <= hour < hi or lo <= hour + 24 < hi


def _plane(lat, lon):
    """Coordinates in kilometres on a flat map around Germany."""
    return np.c_[np.asarray(lon) * 111.3 * np.cos(np.radians(51)),
                 np.asarray(lat) * 111.3]


def _off_line(points, line):
    """Largest distance in km of any of ``points`` from the polyline."""
    worst = 0.0
    for p in points:
        if len(line) == 1:
            best = np.linalg.norm(p - line[0])
        else:
            a, b = line[:-1], line[1:]
            ab = b - a
            length = (ab ** 2).sum(axis=1)
            t = np.where(length > 0,
                         ((p - a) * ab).sum(axis=1) / np.maximum(length, 1e-9),
                         0.0).clip(0, 1)
            best = np.linalg.norm(a + t[:, None] * ab - p, axis=1).min()
        worst = max(worst, best)
    return worst


def short(name):
    """'Mannheim Hbf' -> 'Mannheim', for compact labels."""
    for cut in (" Hauptbahnhof", " Hbf", " Fernbahnhof"):
        name = name.replace(cut, "")
    return name


def route_groups(tables, origin, goal, group, band):
    """Direct trains from origin to goal, combined by the way they run.

    Train numbers do not matter here: all trains that run the same way
    (see ``CORRIDOR_KM``) form one group. Only trains that leave
    ``origin`` in the chosen time band count. Returns the trains (with a
    column ``way``) and a list of groups, largest first. Each group has a
    label, its trains, trip counts, mean delays and the steps from
    origin to goal over the stops most of its trains make.
    """
    catalog, profile, stations = (tables["catalog"], tables["profile"],
                                  tables["stations"])
    trains = direct_trains(catalog, profile, origin, goal, group)
    if trains.empty:
        return trains, []
    trains = trains[[in_band(t, band) for t in trains["ab"]]]
    if trains.empty:
        return trains, []
    trains = trains.reset_index(drop=True)
    coords = stations.set_index("st")
    stops, lines = [], []
    for r in trains.itertuples():
        seq = (catalog[(catalog["train"] == r.train)
                       & catalog["pos"].between(r.pos_a, r.pos_b)]
               .sort_values("pos")["st"].tolist())
        stops.append(seq)
        lines.append(_plane(coords.loc[seq, "lat"], coords.loc[seq, "lon"]))
    parent = list(range(len(trains)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i in range(len(trains)):
        for j in range(i + 1, len(trains)):
            if root(i) == root(j):
                continue
            if max(_off_line(lines[i], lines[j]),
                   _off_line(lines[j], lines[i])) <= CORRIDOR_KM:
                parent[root(j)] = root(i)
    trains["way"] = [root(i) for i in range(len(trains))]
    prof = profile[profile["grp"] == group].set_index(["train", "st"])
    groups = []
    for way, members in trains.groupby("way"):
        idx = list(members.index)
        groups.append(_way(members, [stops[i] for i in idx], prof,
                           origin, goal))
        groups[-1]["way"] = way
    # Name each way by its biggest stations that the other ways skip.
    size = coords["n_trips"]
    for g in groups:
        others = set().union(*[o["keys"] for o in groups if o is not g])
        inner = [k for k in g["keys"][1:-1]]
        own = [k for k in inner if k not in others] or inner
        pick = sorted(own, key=lambda k: -size.get(k, 0))[:2]
        pick = [k for k in inner if k in pick]
        g["label"] = ("über " + " und ".join(short(k) for k in pick)
                      if pick else "ohne Zwischenhalt")
    labels = [g["label"] for g in groups]
    for g in groups:
        if labels.count(g["label"]) > 1:
            g["label"] += f" ({g['first']} Uhr)"
    groups.sort(key=lambda g: -g["n"])
    order = {g["way"]: i for i, g in enumerate(groups)}
    trains["way"] = trains["way"].map(order)
    return trains, groups


def _weighted(pairs):
    """Mean of (value, weight) pairs, skipping missing values."""
    pairs = [(v, w) for v, w in pairs if not pd.isna(v) and w > 0]
    total = sum(w for _, w in pairs)
    if total == 0:
        return np.nan, 0
    return sum(v * w for v, w in pairs) / total, int(total)


def _way(members, stops, prof, origin, goal):
    """One group of trains: key stops, mean delays and steps."""
    weight = dict(zip(members["train"], members["n"]))
    total = sum(weight.values())
    share, place = {}, {}
    for train, seq in zip(members["train"], stops):
        for k, st_name in enumerate(seq):
            share[st_name] = share.get(st_name, 0) + weight[train]
            place.setdefault(st_name, []).append(k / max(len(seq) - 1, 1))
    keys = [st_name for st_name in share
            if share[st_name] >= KEY_SHARE * total
            or st_name in (origin, goal)]
    keys.sort(key=lambda k: (k != origin, k == goal, np.mean(place[k])))
    served = {train: set(seq) for train, seq in zip(members["train"], stops)}

    def get(train, st_name, column):
        key = (train, st_name)
        return prof.at[key, column] if key in prof.index else np.nan

    def count(train, st_name):
        key = (train, st_name)
        return int(prof.at[key, "n"]) if key in prof.index else 0

    trains = list(members["train"])
    start, n0 = _weighted((get(t, origin, "dep_mean"), weight[t])
                          for t in trains)
    measured, _ = _weighted((get(t, goal, "arr_mean"), weight[t])
                            for t in trains)
    steps = [{"kind": "start", "label": f"mitgebracht ab {origin}",
              "value": start, "n": n0, "von": None, "nach": origin}]
    for a, b in zip(keys[:-1], keys[1:]):
        value, n = _weighted(
            (get(t, b, "arr_mean") - get(t, a, "dep_mean"),
             min(count(t, a), count(t, b)))
            for t in trains if a in served[t] and b in served[t])
        steps.append({"kind": "run", "label": f"{a} → {b}", "value": value,
                      "n": n, "von": a, "nach": b})
        if b != goal:
            value, n = _weighted(
                (get(t, b, "dep_mean") - get(t, b, "arr_mean"), count(t, b))
                for t in trains if b in served[t])
            steps.append({"kind": "dwell", "label": f"Halt {b}",
                          "value": value, "n": n, "von": None, "nach": b})
    frame = pd.DataFrame(steps)
    frame["value"] = frame["value"].fillna(0.0)
    return {"keys": keys, "trains": trains, "n_trains": len(trains),
            "n": int(total), "first": members["ab"].min(),
            "last": members["ab"].max(), "dep_mean": start,
            "arr_mean": measured, "added": measured - start,
            "steps": frame, "measured": measured}


def route_steps(catalog, profile, train, pos_a, pos_b, group):
    """Step by step from origin to goal for one train.

    First the delay it brings to the origin, then for every section the
    delay added while running and for every stop in between the delay
    added while standing. The steps add up to about the mean arrival
    delay at the goal; not exactly, because a few trips miss single
    values.
    """
    stops = catalog[(catalog["train"] == train)
                    & catalog["pos"].between(pos_a, pos_b)]
    prof = profile[(profile["train"] == train)
                   & (profile["grp"] == group)].set_index("st")
    names = list(stops["st"])
    steps = [{"kind": "start", "label": f"mitgebracht ab {names[0]}",
              "value": prof["dep_mean"].get(names[0], np.nan),
              "n": prof["n"].get(names[0], 0), "von": None,
              "nach": names[0]}]
    for i in range(1, len(names)):
        steps.append({"kind": "run",
                      "label": f"{names[i - 1]} → {names[i]}",
                      "value": prof["run_gain"].get(names[i], np.nan),
                      "n": prof["n_run"].get(names[i], 0),
                      "von": names[i - 1], "nach": names[i]})
        if i < len(names) - 1:
            steps.append({"kind": "dwell", "label": f"Halt {names[i]}",
                          "value": prof["dwell_gain"].get(names[i], np.nan),
                          "n": prof["n_dwell"].get(names[i], 0),
                          "von": None, "nach": names[i]})
    frame = pd.DataFrame(steps)
    frame["value"] = frame["value"].fillna(0.0)
    measured = prof["arr_mean"].get(names[-1], np.nan)
    return frame, measured
