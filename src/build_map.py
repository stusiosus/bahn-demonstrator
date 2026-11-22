"""Build the first draft of the "Verspaetungswelle" page as static HTML.

Reads the CSV files written by ``prepare_data.py`` and renders an animated
map of long-distance delays over one day, plus two supporting charts.

Usage:
    python src/build_map.py --out output/verspaetungswelle.html
"""

import argparse
import logging
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Green for on time, through yellow and orange, to dark red for 30+ minutes.
DELAY_COLORS = ["#1a9850", "#a6d96a", "#fee08b", "#f46d43", "#a50026"]
DELAY_RANGE = (0, 30)
GERMANY_CENTER = {"lat": 51.2, "lon": 10.4}

log = logging.getLogger(__name__)


def delay_map(frames):
    """Animated map: one dot per station, colored by its average delay."""
    frames = frames.assign(
        clock=pd.to_datetime(frames["frame_time"]).dt.strftime("%H:%M"),
        avg_delay=frames["avg_delay"].round(1),
        punctual_pct=(frames["punctual_share"] * 100).round(0),
    ).sort_values(["clock", "station_name"])
    fig = px.scatter_map(
        frames,
        lat="lat",
        lon="lon",
        color="avg_delay",
        size="departures",
        size_max=22,
        animation_frame="clock",
        hover_name="station_name",
        hover_data={"avg_delay": True, "departures": True,
                    "punctual_pct": True, "canceled": True,
                    "lat": False, "lon": False, "clock": False},
        labels={"avg_delay": "Ø Verspätung (min)",
                "departures": "Abfahrten (letzte Stunde)",
                "punctual_pct": "pünktlich (%)",
                "canceled": "Ausfälle"},
        color_continuous_scale=DELAY_COLORS,
        range_color=DELAY_RANGE,
        center=GERMANY_CENTER,
        zoom=4.9,
        height=680,
        map_style="carto-positron",
    )
    fig.update_layout(margin={"l": 0, "r": 0, "t": 0, "b": 0},
                      coloraxis_colorbar={"title": "Ø min"})
    fig.layout.sliders[0].currentvalue.prefix = "Uhrzeit: "
    fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 600
    fig.layout.updatemenus[0].buttons[0].args[1]["transition"]["duration"] = 300
    return fig


def timeline_chart(timeline):
    """Line chart of national long-distance punctuality over the day."""
    timeline = timeline.assign(
        frame_time=pd.to_datetime(timeline["frame_time"]),
        punctual_pct=timeline["punctual_share"] * 100,
    )
    timeline = timeline[timeline["frame_time"].dt.hour >= 5]
    fig = go.Figure(go.Scatter(
        x=timeline["frame_time"], y=timeline["punctual_pct"],
        mode="lines", line={"width": 3, "color": "#a50026"},
        hovertemplate="%{x|%H:%M}: %{y:.0f} % pünktlich<extra></extra>",
    ))
    fig.update_layout(
        title="Pünktlichkeit über den Tag",
        yaxis={"title": "pünktlich (%)", "range": [0, 100]},
        xaxis={"tickformat": "%H:%M"},
        height=320, margin={"l": 60, "r": 20, "t": 50, "b": 40},
        template="plotly_white",
    )
    return fig


def route_chart(profile):
    """Bar chart: average ICE delay by stop number along the route."""
    fig = go.Figure(go.Bar(
        x=profile["stop_index"], y=profile["avg_delay"],
        marker={"color": profile["avg_delay"], "colorscale": DELAY_COLORS,
                "cmin": DELAY_RANGE[0], "cmax": DELAY_RANGE[1]},
        hovertemplate="%{x}. Halt: Ø %{y:.1f} min<extra></extra>",
    ))
    fig.update_layout(
        title="Welle entlang der Strecke (ICE, Oktober)",
        xaxis={"title": "wievielter Halt der Fahrt", "dtick": 1},
        yaxis={"title": "Ø Verspätung (min)"},
        height=320, margin={"l": 60, "r": 20, "t": 50, "b": 40},
        template="plotly_white",
    )
    return fig


PAGE = """<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Die Verspätungswelle</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 0 auto;
         max-width: 1100px; padding: 16px; color: #1d1d1f;
         background: #ffffff; }}
  h1 {{ margin-bottom: 4px; }}
  .lead {{ color: #555; margin-top: 0; }}
  .row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  @media (max-width: 800px) {{ .row {{ grid-template-columns: 1fr; }} }}
  footer {{ color: #777; font-size: 0.85em; margin-top: 24px; }}
</style>
</head>
<body>
<h1>Die Verspätungswelle</h1>
<p class="lead">Fernverkehr am {day}, dem unpünktlichsten Tag im
Oktober 2026. Jeder Punkt ist ein Bahnhof: die Farbe zeigt die
durchschnittliche Abfahrtsverspätung der letzten Stunde, die Größe, wie
viele Fernzüge dort abgefahren sind. Mit ▶ startet der Tag.</p>
{map_html}
<div class="row">
  <div>{timeline_html}</div>
  <div>{route_html}</div>
</div>
<footer>Entwurf. Daten: Deutsche Bahn über piebro/deutsche-bahn-data
(CC BY 4.0); Bahnhofskoordinaten: db-stations, berechnet aus DB Open Data.
Pünktlich = Abfahrt weniger als 6 Minuten verspätet, Ausfälle nicht
mitgezählt; Verspätungen über 300 Minuten als Datenfehler entfernt.</footer>
</body>
</html>
"""


def main():
    """Read processed CSVs and write the HTML page."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path,
                        default=Path("output/verspaetungswelle.html"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    frames = pd.read_csv(args.in_dir / "day_frames.csv", dtype={"eva": str})
    timeline = pd.read_csv(args.in_dir / "day_timeline.csv")
    profile = pd.read_csv(args.in_dir / "route_profile.csv")
    day = pd.to_datetime(frames["frame_time"]).dt.strftime("%d.%m.%Y").iloc[0]

    page = PAGE.format(
        day=day,
        map_html=delay_map(frames).to_html(full_html=False,
                                           include_plotlyjs=True,
                                           auto_play=False,
                                           config={"displayModeBar": False}),
        timeline_html=timeline_chart(timeline).to_html(
            full_html=False, include_plotlyjs=False),
        route_html=route_chart(profile).to_html(full_html=False,
                                                include_plotlyjs=False),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")
    log.info("Wrote %s", args.out)


if __name__ == "__main__":
    main()
