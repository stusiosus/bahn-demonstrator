"""Streamlit prototype for "Wann komme ich wirklich an?".

A first draft to test visualisation and performance. It only reads the
small files written by ``src/build_prototype.py``.

Usage:
    streamlit run app/streamlit_app.py
"""

import json
import time
from datetime import date, datetime, time as clock
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import charts
from connections import leg_table, search, stop_times
from forecast import forecast

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed" / "prototype"
DAYPARTS = ["Morgen", "Mittag", "Nachmittag", "Abend"]
MIN_TRIPS_PER_SEGMENT = 30
AUTO_VIA = "– automatisch –"
DEFAULT_FROM, DEFAULT_TO = "Leipzig Hbf", "Düsseldorf Hbf"

st.set_page_config(page_title="Wann komme ich wirklich an?", page_icon="🚆",
                   layout="wide")


# Data loading -------------------------------------------------------------

@st.cache_data
def load_tables():
    """Read the precomputed tables once per server process."""
    segments = pd.read_parquet(DATA_DIR / "segments.parquet")
    dwell = pd.read_parquet(DATA_DIR / "dwell.parquet")
    trains = pd.read_parquet(DATA_DIR / "trains.parquet")
    metrics = json.loads((DATA_DIR / "metrics.json").read_text("utf-8"))
    return segments, dwell, trains, metrics


@st.cache_resource
def load_models():
    """Load the quantile models once and share them across sessions."""
    return joblib.load(DATA_DIR / "models.joblib")


@st.cache_data
def load_network(trains):
    """Stop times and all rideable legs, built once from the catalog."""
    times = stop_times(trains)
    return times, leg_table(times)


def data_missing():
    """Explain how to build the data if the app is started too early."""
    if (DATA_DIR / "models.joblib").exists():
        return False
    st.error("Die vorberechneten Daten fehlen. Bitte zuerst "
             "`python src/build_prototype.py` ausführen oder mit "
             "`docker compose up` starten.")
    return True


# View 1: where do delays arise? -------------------------------------------

def aggregate(frame, keys, value, dayparts):
    """Weighted mean of ``value`` over the selected dayparts."""
    frame = frame[frame["daypart"].isin(dayparts)]
    frame = frame.assign(weighted=frame[value] * frame["n"])
    grouped = frame.groupby(keys, as_index=False).agg(
        n=("n", "sum"), weighted=("weighted", "sum"))
    grouped[value] = grouped["weighted"] / grouped["n"]
    return grouped.drop(columns="weighted")


def page_hotspots(segments, dwell, timings):
    """First view: historical hotspots in the long-distance network."""
    st.subheader("Wo entsteht Verspätung?")
    st.caption("ICE und IC im Oktober 2026. Linien: Minuten, die Züge auf "
               "diesem Abschnitt im Schnitt dazubekommen. Punkte: Minuten, "
               "die beim Halten im Bahnhof verloren gehen.")
    dayparts = st.segmented_control("Tageszeit", DAYPARTS, default=DAYPARTS,
                                    selection_mode="multi")
    if not dayparts:
        st.info("Bitte mindestens eine Tageszeit wählen.")
        return
    started = time.perf_counter()
    seg = aggregate(segments, ["von", "nach", "von_lat", "von_lon",
                               "nach_lat", "nach_lon"], "run_loss", dayparts)
    seg = seg[seg["n"] >= MIN_TRIPS_PER_SEGMENT]
    stations = aggregate(dwell, ["st", "lat", "lon"], "dwell_loss", dayparts)
    stations = stations[stations["n"] >= MIN_TRIPS_PER_SEGMENT]
    st.plotly_chart(charts.hotspot_map(seg, stations), width="stretch")
    timings["Netzkarte"] = time.perf_counter() - started

    left, right = st.columns(2)
    with left:
        st.markdown("**Abschnitte mit dem größten Zuwachs**")
        top = seg.nlargest(8, "run_loss")
        st.dataframe(pd.DataFrame({
            "Abschnitt": top["von"] + " → " + top["nach"],
            "Ø Min.": top["run_loss"].round(1), "Fahrten": top["n"]}),
            hide_index=True, width="stretch")
    with right:
        st.markdown("**Bahnhöfe mit dem größten Verlust beim Halten**")
        top = stations.nlargest(8, "dwell_loss")
        st.dataframe(pd.DataFrame({
            "Bahnhof": top["st"], "Ø Min.": top["dwell_loss"].round(1),
            "Halte": top["n"]}), hide_index=True, width="stretch")


# View 2: my trip -----------------------------------------------------------

def option_label(option):
    """One line per connection: times, changes, trains."""
    trains = " → ".join(leg["train"] for leg in option["legs"])
    duration = option["arr"] - option["dep"]
    change = ("direkt" if option["changes"] == 0
              else f"1 Umstieg in {option['legs'][1]['from_st']}")
    return (f"ab {charts.fmt_clock(option['dep'])} · an "
            f"{charts.fmt_clock(option['arr'])} · "
            f"{int(duration // 60)}:{int(duration % 60):02d} h · {change} · "
            f"{trains}")


def trip_inputs(stations):
    """Origin, destination, optional change station, date, time, delay."""
    col_from, col_to, col_via = st.columns(3)
    with col_from:
        origin = st.selectbox("Von", stations,
                              index=stations.index(DEFAULT_FROM))
    with col_to:
        dest = st.selectbox("Nach", stations, index=stations.index(DEFAULT_TO))
    with col_via:
        via = st.selectbox("Umstieg in (optional)", [AUTO_VIA] + stations)
    col_date, col_time, col_delay = st.columns(3)
    with col_date:
        day = st.date_input("Datum", value=date.today(), format="DD.MM.YYYY")
    with col_time:
        now = datetime.now()
        start = st.time_input("Abfahrt ab", value=clock(now.hour, 0),
                              step=900)
    with col_delay:
        known = st.toggle("Mein Zug ist schon verspätet")
        delay = (st.slider("Aktuelle Verspätung (Min.)", 0, 60, 10)
                 if known else None)
    return {"origin": origin, "dest": dest,
            "via": None if via == AUTO_VIA else via,
            "weekday": (day.weekday() + 1) % 7,  # 0 = Sonntag, wie im Training
            "minutes": start.hour * 60 + start.minute, "delay": delay}


def show_result(result, option, delay):
    """Headline, change probability and delay distribution."""
    planned = result.planned_arrival
    dest = option["legs"][-1]["to_st"]
    st.markdown(f"### Ankunft in {dest}: wahrscheinlich "
                f"**{charts.fmt_clock(planned + result.quantile(0.5))}** "
                f"(geplant {charts.fmt_clock(planned)})")
    cols = st.columns(3 if result.p_change is not None else 2)
    cols[0].metric("Mit 80 % Wahrscheinlichkeit zwischen",
                   f"{charts.fmt_clock(planned + result.quantile(0.1))} – "
                   f"{charts.fmt_clock(planned + result.quantile(0.9))}")
    cols[1].metric("Pünktlich (unter 6 Min.)",
                   f"{(result.samples < 6).mean():.0%}")
    if result.p_change is not None:
        cols[2].metric(f"Umstieg in {result.change_station} klappt",
                       f"{result.p_change:.0%}")
        if result.fallback:
            st.caption(f"Verpasst man den Anschluss, geht es mit "
                       f"{result.fallback['train']} weiter (planmäßig an "
                       f"{charts.fmt_clock(result.fallback['planned_arrival'])})."
                       f" Das ist in der Verteilung unten schon eingerechnet.")
    if delay is not None:
        st.caption(f"Gerechnet mit {delay} Minuten aktueller Verspätung am "
                   f"Startbahnhof.")
    st.markdown("**Wie spät komme ich an?** Verteilung aus "
                f"{len(result.samples):,} simulierten Fahrten".replace(",", "."))
    st.plotly_chart(charts.delay_distribution(result.bucket_shares()),
                    width="stretch")


def page_trip(trains, bundle, metrics, timings):
    """Second view: forecast for a trip from A to B."""
    st.subheader("Meine Fahrt")
    times, legs = load_network(trains)
    stations = sorted(times["st"].unique())
    inputs = trip_inputs(stations)
    if inputs["origin"] == inputs["dest"]:
        st.info("Start und Ziel sind gleich.")
        return

    started = time.perf_counter()
    options = search(legs, inputs["origin"], inputs["dest"],
                     inputs["minutes"], inputs["via"])
    timings["Verbindungssuche"] = time.perf_counter() - started
    if not options:
        st.warning("Keine Verbindung mit höchstens einem Umstieg gefunden. "
                   "Der Prototyp kennt nur ICE und IC.")
        return
    labels = [option_label(o) for o in options]
    choice = (st.radio("Verbindung", range(len(options)),
                       format_func=labels.__getitem__)
              if len(options) > 1 else 0)
    if len(options) == 1:
        st.markdown(f"**Verbindung:** {labels[0]}")
    option = options[choice]

    started = time.perf_counter()
    result = forecast(bundle, times, legs, option, inputs["weekday"],
                      inputs["delay"], metrics["first_departure"])
    timings["Prognose"] = time.perf_counter() - started

    show_result(result, option, inputs["delay"])
    st.plotly_chart(charts.connection_map(result.stops), width="stretch")
    st.markdown("**Wie die Unsicherheit mit jedem Halt wächst**")
    st.plotly_chart(charts.fan_chart(result.stops), width="stretch")
    st.caption("Prototyp: Fahrplan aus dem Oktober 2026, jeder Zug wird als "
               "täglich verkehrend angenommen. Nur ICE und IC, höchstens ein "
               "Umstieg, mindestens 6 Minuten Umsteigezeit.")


# View 3: how good is the model? ---------------------------------------------

def page_model(metrics):
    """Third view: honest comparison against rules of thumb."""
    st.subheader("Wie gut ist das Modell?")
    st.caption(f"Gelernt auf {metrics['train_month']}, getestet auf "
               f"{metrics['test_month']}: Fahrten, die das Modell nie "
               f"gesehen hat.")
    for variant, title in (("mit_verspaetung", "Wenn die aktuelle Verspätung "
                                               "bekannt ist"),
                           ("ohne_verspaetung", "Vor der Fahrt, ohne "
                                                "aktuelle Verspätung")):
        result = metrics[variant]
        st.markdown(f"**{title}**")
        cols = st.columns(len(result["mae"]) + 1)
        best_rule = min(v for k, v in result["mae"].items() if k != "Modell")
        for col, (name, value) in zip(cols, result["mae"].items()):
            delta = (f"{value - best_rule:+.1f} Min. ggü. bester Faustregel"
                     if name == "Modell" else None)
            col.metric(name, f"{value:.1f} Min. daneben", delta,
                       delta_color="inverse")
        cols[-1].metric("80-%-Spanne trifft", f"{result['coverage']:.0%}",
                        f"Ø {result['band_width']:.0f} Min. breit",
                        delta_color="off")
    st.plotly_chart(charts.model_comparison(
        metrics["mit_verspaetung"]["by_distance"]), width="stretch")


def main():
    """Assemble the app."""
    if data_missing():
        return
    timings = {}
    started = time.perf_counter()
    segments, dwell, trains, metrics = load_tables()
    bundle = load_models()
    timings["Daten laden"] = time.perf_counter() - started

    st.title("🚆 Wann komme ich wirklich an?")
    st.caption("Erster Prototyp · Daten: Deutsche Bahn über "
               "piebro/deutsche-bahn-data (CC BY 4.0)")
    tab_trip, tab_hot, tab_model = st.tabs(
        ["Meine Fahrt", "Wo entsteht Verspätung?", "Wie gut ist das Modell?"])
    with tab_trip:
        page_trip(trains, bundle, metrics, timings)
    with tab_hot:
        page_hotspots(segments, dwell, timings)
    with tab_model:
        page_model(metrics)
    st.caption("Rechenzeit dieses Durchlaufs · " + " · ".join(
        f"{name}: {seconds * 1000:.0f} ms" for name, seconds in timings.items()))


main()
