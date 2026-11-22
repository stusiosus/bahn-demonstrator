"""Plotly figures for the prototype. No Streamlit code in here."""

import numpy as np
import pandas as pd
import plotly.colors as pc
import plotly.graph_objects as go

# Colour-blind friendly scale; line width repeats the same information.
COLORSCALE = "Cividis"
MAP_STYLE = "carto-positron"
GERMANY = {"lat": 51.2, "lon": 10.4}
DELAY_BINS = [(-np.inf, 0, "holt auf"), (0, 1, "unter 1 Min."),
              (1, 2, "1–2 Min."), (2, 3, "2–3 Min."), (3, 5, "3–5 Min."),
              (5, 8, "5–8 Min."), (8, np.inf, "über 8 Min.")]
LINE_WIDTHS = [1.2, 1.6, 2.2, 3, 4, 5.5, 7.5]
ROUTE_COLOR_MAX = 15
DARK = "#00204d"


def sample_colors(n):
    """``n`` evenly spaced colours from the colour scale."""
    return pc.sample_colorscale(COLORSCALE, np.linspace(0, 1, n))


def fmt_clock(minutes):
    """Minutes on the travel-day timeline as HH:MM."""
    minutes = int(round(minutes)) % (24 * 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def hotspot_map(segments, dwell):
    """Network map: lines for track sections, dots for station dwell."""
    fig = go.Figure()
    for (low, high, label), color, width in zip(
            DELAY_BINS, sample_colors(len(DELAY_BINS)), LINE_WIDTHS):
        part = segments[(segments["run_loss"] >= low)
                        & (segments["run_loss"] < high)]
        lat, lon = [], []
        for row in part.itertuples():
            lat += [row.von_lat, row.nach_lat, None]
            lon += [row.von_lon, row.nach_lon, None]
        fig.add_trace(go.Scattermap(lat=lat, lon=lon, mode="lines",
                                    line={"width": width, "color": color},
                                    name=label, hoverinfo="skip"))
    # Invisible points in the middle of each section carry the tooltip.
    fig.add_trace(go.Scattermap(
        lat=(segments["von_lat"] + segments["nach_lat"]) / 2,
        lon=(segments["von_lon"] + segments["nach_lon"]) / 2,
        mode="markers", marker={"size": 10, "opacity": 0},
        text=segments["von"] + " → " + segments["nach"],
        customdata=np.stack([segments["run_loss"], segments["n"]], axis=1),
        hovertemplate="%{text}<br>Ø %{customdata[0]:+.1f} Min. auf der Strecke"
                      "<br>%{customdata[1]} Fahrten<extra></extra>",
        showlegend=False))
    fig.add_trace(go.Scattermap(
        lat=dwell["lat"], lon=dwell["lon"], mode="markers",
        marker={"size": np.clip(dwell["dwell_loss"], 0, 4) * 5 + 4,
                "color": "#555", "opacity": 0.6},
        text=dwell["st"], customdata=np.stack([dwell["dwell_loss"]], axis=1),
        hovertemplate="%{text}<br>Ø %{customdata[0]:+.1f} Min. beim Halten"
                      "<extra></extra>",
        name="Bahnhof: Verlust beim Halten"))
    fig.update_layout(map={"style": MAP_STYLE, "center": GERMANY, "zoom": 5},
                      height=640, margin={"l": 0, "r": 0, "t": 0, "b": 0},
                      legend={"x": 0.01, "y": 0.99, "title": "Zuwachs je Fahrt",
                              "bgcolor": "rgba(255,255,255,0.85)"})
    return fig


def delay_distribution(shares):
    """Bars: how likely each delay bucket is at the destination."""
    colors = sample_colors(len(shares))
    fig = go.Figure(go.Bar(
        x=shares["bucket"], y=shares["share"] * 100, marker_color=colors,
        text=[f"{s:.0%}" if s >= 0.005 else "" for s in shares["share"]],
        textposition="outside",
        hovertemplate="%{x} Min.: %{y:.1f} %<extra></extra>"))
    fig.update_layout(
        height=300, template="plotly_white", showlegend=False,
        margin={"l": 50, "r": 20, "t": 20, "b": 50},
        xaxis={"title": "Verspätung bei Ankunft (Minuten)"},
        yaxis={"title": "Wahrscheinlichkeit (%)",
               "range": [0, max(5, shares["share"].max() * 100 * 1.25)]})
    return fig


def fan_chart(stops):
    """Uncertainty band along the route: it widens with every stop."""
    x = np.arange(len(stops))
    labels = [f"{st}<br>{fmt_clock(t)}" for st, t
              in zip(stops["st"], stops["planned"])]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=stops["q90"], mode="lines",
                             line={"width": 0}, hoverinfo="skip",
                             showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=stops["q10"], mode="lines",
                             line={"width": 0}, fill="tonexty",
                             fillcolor="rgba(0,32,77,0.18)",
                             name="80-%-Spanne", hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=x, y=stops["q50"], mode="lines+markers", name="wahrscheinlich",
        line={"color": DARK, "width": 3}, text=stops["st"],
        customdata=np.stack([stops["q10"], stops["q90"]], axis=1),
        hovertemplate="%{text}<br>wahrscheinlich %{y:+.0f} Min."
                      "<br>80 %: %{customdata[0]:+.0f} bis "
                      "%{customdata[1]:+.0f} Min.<extra></extra>"))
    change = stops.index[stops["leg"].diff() == 1]
    for pos in change:
        fig.add_vline(x=pos - 0.5, line={"dash": "dash", "color": "#999"},
                      annotation_text="Umstieg", annotation_position="top")
    fig.add_hline(y=0, line={"dash": "dot", "color": "#888"})
    fig.update_layout(height=380, template="plotly_white",
                      xaxis={"tickvals": x, "ticktext": labels,
                             "tickangle": -45},
                      yaxis={"title": "Verspätung (Min.)"},
                      margin={"l": 60, "r": 20, "t": 30, "b": 110},
                      legend={"orientation": "h", "y": 1.12})
    return fig


def connection_map(stops):
    """Animated map: the train moves stop by stop, coloured by its delay."""
    lats, lons = stops["lat"].tolist(), stops["lon"].tolist()
    names, delays = stops["st"].tolist(), stops["q50"].tolist()
    base = []
    for leg, color in zip(sorted(stops["leg"].unique()), [DARK, "#7f7f7f"]):
        part = stops[stops["leg"] == leg]
        base.append(go.Scattermap(
            lat=part["lat"], lon=part["lon"], mode="lines+markers",
            line={"width": 4, "color": color}, marker={"size": 7,
                                                        "color": color},
            text=part["st"], hoverinfo="text", name=f"Zug {leg}"))
    marker = {"size": 24, "colorscale": COLORSCALE, "cmin": 0,
              "cmax": ROUTE_COLOR_MAX,
              "colorbar": {"title": "Min.", "thickness": 12, "len": 0.6}}
    frames = [go.Frame(name=str(i), data=base + [go.Scattermap(
        lat=[lats[i]], lon=[lons[i]], mode="markers+text",
        marker={**marker, "color": [delays[i]]},
        text=[f"{names[i]}  {delays[i]:+.0f} Min."],
        textposition="top right", showlegend=False, hoverinfo="skip")])
        for i in range(len(names))]
    # Fit the route into roughly 700 x 450 px (web-mercator: at zoom z the
    # world is 256 * 2**z px wide; latitude degrees are ~1.6x taller here).
    span = max(np.ptp(lons), np.ptp(lats) * 1.6 * 700 / 450, 0.3)
    zoom = float(np.clip(np.log2(700 * 360 / 256 / (span * 1.8)), 4, 9))
    fig = go.Figure(data=frames[0].data, frames=frames)
    fig.update_layout(
        map={"style": MAP_STYLE, "zoom": zoom,
             "center": {"lat": float(np.mean(lats)),
                        "lon": float(np.mean(lons))}},
        height=520, margin={"l": 0, "r": 0, "t": 0, "b": 0},
        legend={"x": 0.01, "y": 0.99, "bgcolor": "rgba(255,255,255,0.85)"},
        updatemenus=[{"type": "buttons", "x": 0.02, "y": 0.06,
                      "buttons": [{"label": "▶ Fahrt abspielen",
                                   "method": "animate",
                                   "args": [None, {"frame": {"duration": 700,
                                                             "redraw": True},
                                                   "fromcurrent": True}]}]}],
        sliders=[{"steps": [{"label": n, "method": "animate",
                             "args": [[str(i)], {"mode": "immediate",
                                                 "frame": {"redraw": True}}]}
                            for i, n in enumerate(names)],
                  "currentvalue": {"prefix": "Halt: "}, "x": 0.22,
                  "len": 0.76, "y": 0.06}])
    return fig


def model_comparison(by_distance):
    """Grouped bars: model vs. rule of thumb by distance to destination."""
    by_distance = pd.DataFrame(by_distance)
    fig = go.Figure([
        go.Bar(x=by_distance["Halte"], y=by_distance["Faustregel"],
               name="Faustregel", marker_color="#bbbbbb"),
        go.Bar(x=by_distance["Halte"], y=by_distance["Modell"], name="Modell",
               marker_color=DARK)])
    fig.update_layout(barmode="group", height=320, template="plotly_white",
                      title="Je weiter das Ziel, desto mehr hilft das Modell",
                      xaxis={"title": "Halte bis zum Ziel"},
                      yaxis={"title": "Ø Fehler (Min.)"})
    return fig
