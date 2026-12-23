"""Plotly figures. No Streamlit code in here.

Colours: blue where trains usually catch up, pale yellow around zero, orange
to dark red where delay is added. Blue against red stays distinguishable
with the common forms of colour blindness. Grey means too few trips.
"""

import numpy as np
import pandas as pd
import plotly.colors as pc
import plotly.graph_objects as go

from core import MIN_TRIPS, de, signed

GAIN_SCALE = [[0.0, "#2c7bb6"], [0.2, "#92c5de"], [0.333, "#f6e27a"],
              [0.6, "#f4874b"], [1.0, "#b2182b"]]
RANGES = {"gain": (-2.0, 4.0), "per_hour": (-4.0, 8.0)}
SPARSE = "#b8b8b8"
ACCENT = "#6a3d9a"
FONT = {"family": "Source Sans Pro, sans-serif", "size": 13}
GERMANY = ([47.2, 55.1], [5.6, 15.3])
# A few big stations get a label on the overview map, for orientation.
CITIES = {"Hamburg Hbf": "Hamburg", "Berlin Hauptbahnhof": "Berlin",
          "Hannover Hbf": "Hannover", "Köln Hbf": "Köln",
          "Dortmund Hbf": "Dortmund", "Leipzig Hbf": "Leipzig",
          "Dresden Hbf": "Dresden", "Frankfurt (Main) Hbf": "Frankfurt",
          "Nürnberg Hbf": "Nürnberg", "Stuttgart Hbf": "Stuttgart",
          "München Hbf": "München", "Mannheim Hbf": "Mannheim",
          "Erfurt Hbf": "Erfurt", "Kassel-Wilhelmshöhe": "Kassel",
          "Bremen Hbf": "Bremen"}
# Sections longer than this (planned minutes) run across other lines and
# are drawn thin so they do not hide the stops in between.
LONG_SECTION = 60
N_COLOURS = 9


def gain_colour(value, metric="gain"):
    """Colour for a mean gain (minutes, or minutes per hour)."""
    lo, hi = RANGES[metric]
    share = float(np.clip((value - lo) / (hi - lo), 0, 1))
    return pc.sample_colorscale(GAIN_SCALE, share)[0]


def _layout(fig, height):
    """Common look. ``height=None`` lets the figure fill its box on the
    page (used for the maps, which fill the browser window)."""
    if height is None:
        fig.update_layout(autosize=True)
    else:
        fig.update_layout(height=height)
    fig.update_layout(margin={"l": 10, "r": 10, "t": 10, "b": 10},
                      font=FONT, plot_bgcolor="white",
                      paper_bgcolor="rgba(0,0,0,0)", showlegend=False)
    return fig


def _line_coords(rows):
    """Lat/lon lists with a gap (None) between the lines."""
    lat, lon = [], []
    for r in rows.itertuples():
        lat += [r.lat_a, r.lat_b, None]
        lon += [r.lon_a, r.lon_b, None]
    return lat, lon


# The maps fill the browser window (see page_network.MAP_CSS); their
# height is set by the page, not here.
# Width / height of the map area when it spans the whole page. A bit
# narrower than most screens, so the map is always as tall as it can be;
# the extra width shows the neighbouring countries.
MAP_ASPECT = 1.15
# Height in pixels of the strip at the bottom of the month film that holds
# the play button and the month slider, lying on the map.
CONTROLS = 100


def _germany():
    """Map ranges: all of Germany, widened to fill the page."""
    lat, lon = (pd.Series(r) for r in GERMANY)
    return _frame(lat, lon, pad=0, aspect=MAP_ASPECT)


def network_map(net, stations, metric, route=None, faded=False):
    """Germany map: every section a straight line, coloured by gain.

    ``net`` is the undirected network from ``core.undirected``. ``route``
    (optional) is a frame with the sections of one connection, drawn on
    top with their own values. ``faded`` dims the network behind it.
    """
    fig = go.Figure()
    lo, hi = RANGES[metric]
    edges = np.linspace(lo, hi, N_COLOURS + 1)
    enough = net[net["n"] >= MIN_TRIPS]
    sparse = net[net["n"] < MIN_TRIPS]
    alpha = 0.25 if faded else 0.9
    if not sparse.empty:
        lat, lon = _line_coords(sparse)
        fig.add_trace(go.Scattergeo(lat=lat, lon=lon, mode="lines",
                                    line={"color": SPARSE, "width": 1},
                                    opacity=alpha, hoverinfo="skip"))
    bins = np.clip(np.digitize(enough[metric], edges) - 1, 0, N_COLOURS - 1)
    busy = enough["n"] >= enough["n"].quantile(0.5)
    long = enough["plan_min"] > LONG_SECTION
    width = np.where(long, 1.2, np.where(busy, 4.5, 2.5))
    for w in sorted(set(width)):
        for b in range(N_COLOURS):
            rows = enough[(bins == b) & (width == w)]
            if rows.empty:
                continue
            lat, lon = _line_coords(rows)
            mid = (edges[b] + edges[b + 1]) / 2
            fig.add_trace(go.Scattergeo(
                lat=lat, lon=lon, mode="lines",
                line={"color": gain_colour(mid, metric), "width": w},
                opacity=alpha, hoverinfo="skip"))
    unit = "Min." if metric == "gain" else "Min. je Stunde"
    if not faded:
        hover = [f"<b>{r.a} – {r.b}</b><br>beide Richtungen: "
                 f"{signed(getattr(r, metric))} {unit}<br>{r.labels}"
                 + ("" if r.regular else "<br><i>nur zeitweise befahren</i>")
                 for r in net.itertuples()]
        fig.add_trace(go.Scattergeo(
            lat=(net["lat_a"] + net["lat_b"]) / 2,
            lon=(net["lon_a"] + net["lon_b"]) / 2,
            mode="markers", marker={"size": 14, "opacity": 0},
            hovertext=hover, hoverinfo="text"))
    used = pd.unique(pd.concat([net["a"], net["b"]]))
    pts = stations[stations["st"].isin(used)]
    fig.add_trace(go.Scattergeo(
        lat=pts["lat"], lon=pts["lon"], mode="markers",
        marker={"size": 4, "color": "#555"}, opacity=0.6 if not faded
        else 0.3,
        hovertext=[f"<b>{r.st}</b><br>{de(r.n_trips, 0)} Fernzug-Fahrten"
                   + (f"<br>Beim Halt: {signed(r.dwell_gain)} Min. im Schnitt"
                      if r.n_dwell >= MIN_TRIPS else "")
                   for r in pts.itertuples()],
        hoverinfo="text"))
    if route is not None and not route.empty:
        for r in route.itertuples():
            sure = r.n >= MIN_TRIPS
            fig.add_trace(go.Scattergeo(
                lat=[r.lat_a, r.lat_b], lon=[r.lon_a, r.lon_b],
                mode="lines", hoverinfo="skip", opacity=1 if sure else 0.6,
                line={"color": gain_colour(r.value, "gain"),
                      "width": 7 if sure else 5}))
        fig.add_trace(go.Scattergeo(
            lat=(route["lat_a"] + route["lat_b"]) / 2,
            lon=(route["lon_a"] + route["lon_b"]) / 2,
            mode="markers", marker={"size": 16, "opacity": 0},
            hovertext=route["hover"], hoverinfo="text"))
        ends = pd.concat([route[["a", "lat_a", "lon_a"]].set_axis(
            ["st", "lat", "lon"], axis=1), route[["b", "lat_b", "lon_b"]]
            .set_axis(["st", "lat", "lon"], axis=1)]).drop_duplicates("st")
        fig.add_trace(go.Scattergeo(
            lat=ends["lat"], lon=ends["lon"], mode="markers+text",
            marker={"size": 9, "color": "white"}, text=ends["st"],
            textposition="top right", textfont={"size": 11, "color": "#222"},
            hoverinfo="skip"))
        fig.add_trace(go.Scattergeo(
            lat=ends["lat"], lon=ends["lon"], mode="markers",
            marker={"size": 6, "color": "#222"}, hoverinfo="skip"))
        lat_range, lon_range = _frame(ends["lat"], ends["lon"],
                                      aspect=MAP_ASPECT)
    else:
        cities = stations[stations["st"].isin(CITIES)]
        fig.add_trace(go.Scattergeo(
            lat=cities["lat"], lon=cities["lon"], mode="text",
            text=cities["st"].map(CITIES), textposition="top center",
            textfont={"size": 12, "color": "#333"}, hoverinfo="skip"))
        lat_range, lon_range = _germany()
    _geo(fig, lat_range, lon_range)
    fig.update_layout(hoverlabel={"bgcolor": "white", "font_size": 13},
                      dragmode="pan")
    return _layout(fig, None)


def _geo(fig, lat_range, lon_range):
    """The plain base map: land, water, borders."""
    fig.update_geos(
        projection_type="mercator", resolution=50,
        lataxis_range=lat_range, lonaxis_range=lon_range,
        showland=True, landcolor="#f4f4f1", showocean=True,
        oceancolor="#e6eef4", showlakes=True, lakecolor="#e6eef4",
        showcountries=True, countrycolor="#9a9a9a", countrywidth=1,
        showcoastlines=True, coastlinecolor="#b5c3cc",
        showrivers=False, showframe=False, bgcolor="rgba(0,0,0,0)")


def _frame(lat, lon, pad=0.6, aspect=0.85):
    """Map ranges around some points that fill the map area.

    ``aspect`` is width / height of the map area. In this projection one
    degree of latitude looks about 1.6 times as long as one degree of
    longitude in Germany, so both spans are widened until they match.
    """
    stretch = 1.6
    lat_mid = (lat.min() + lat.max()) / 2
    lon_mid = (lon.min() + lon.max()) / 2
    lat_span = max(lat.max() - lat.min() + 2 * pad, 1.5)
    lon_span = max(lon.max() - lon.min() + 4 * pad, 1.5)  # room for names
    lat_span = max(lat_span, lon_span / (aspect * stretch))
    lon_span = max(lon_span, lat_span * aspect * stretch)
    return ([lat_mid - lat_span / 2, lat_mid + lat_span / 2],
            [lon_mid - lon_span / 2, lon_mid + lon_span / 2])


def gain_legend(metric="gain"):
    """Small horizontal colour key."""
    values = np.linspace(*RANGES[metric], 7)
    fig = go.Figure(go.Bar(
        x=[1] * len(values), y=[""] * len(values), orientation="h",
        marker_color=[gain_colour(v, metric) for v in values],
        text=[signed(v, 0) for v in values], textposition="inside",
        insidetextanchor="middle", hoverinfo="skip"))
    fig.update_layout(barmode="stack", height=40,
                      margin={"l": 0, "r": 0, "t": 0, "b": 0},
                      paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", showlegend=False,
                      font=FONT)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def route_waterfall(steps, measured):
    """How the delay builds up from origin to goal, step by step.

    Floating bars: each bar starts where the previous one ended. Red
    where delay is added, blue where it is made up, hatched with fewer
    than ``MIN_TRIPS`` trips, purple the sum at the goal.
    """
    values = steps["value"].to_numpy(dtype=float)
    ends = np.cumsum(values)
    bases = np.r_[0.0, ends[:-1]]
    bases[0] = 0.0
    colours = ["#7f7f7f" if r.kind == "start" else gain_colour(r.value)
               for r in steps.itertuples()]
    hatch = ["/" if r.n < MIN_TRIPS else "" for r in steps.itertuples()]
    labels = list(steps["label"]) + ["ergibt am Ziel"]
    total = float(ends[-1])
    fig = go.Figure(go.Bar(
        x=labels, y=list(values) + [total], base=list(bases) + [0.0],
        marker={"color": colours + [ACCENT],
                "pattern": {"shape": hatch + [""], "fgcolor": "white",
                            "size": 6, "solidity": 0.35}},
        text=[signed(v) for v in values] + [de(total)],
        textposition="outside", cliponaxis=False,
        customdata=list(steps["n"]) + [None],
        hovertemplate="%{x}: %{text} Min.<extra></extra>"))
    if not np.isnan(measured):
        fig.add_hline(y=measured, line_dash="dash", line_color=ACCENT,
                      annotation_text=f"gemessen am Ziel: {de(measured)} Min.",
                      annotation_position="top left",
                      annotation_font_color=ACCENT)
    fig.update_yaxes(title="Verspätung in Minuten", gridcolor="#eee",
                     zeroline=True, zerolinecolor="#999")
    fig.update_xaxes(tickangle=-35)
    fig = _layout(fig, 440)
    fig.update_layout(margin={"t": 30})
    return fig


def band_chart(rows, metric):
    """Gain on one section by time of day, weekdays vs weekends."""
    from core import BANDS, GROUPS
    fig = go.Figure()
    order = [b for b in BANDS if b != "alle"]
    unit = "Min." if metric == "gain" else "Min./Std."
    for grp, colour in (("werktags", "#4d4d4d"), ("wochenende", "#9e9ac8")):
        part = rows[rows["grp"] == grp].set_index("band").reindex(order)
        ok = part["n"] >= MIN_TRIPS
        fig.add_trace(go.Bar(
            x=[BANDS[b] for b in order],
            y=part[metric].where(ok), name=GROUPS[grp],
            marker_color=colour, customdata=part["n"].fillna(0),
            text=[signed(v) if v == v else "zu wenige" for v in
                  part[metric].where(ok)],
            textposition="outside", cliponaxis=False,
            hovertemplate="%{x}: %{text} " + unit +
                          " (%{customdata:.0f} Fahrten)<extra>" +
                          GROUPS[grp] + "</extra>"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title=f"dazugekommen ({unit})", gridcolor="#eee",
                     zeroline=True, zerolinecolor="#999")
    fig = _layout(fig, 300)
    fig.update_layout(showlegend=True, legend={"orientation": "h", "y": 1.15})
    return fig


def gain_histogram(gains):
    """How often how many minutes were added: one bar per step.

    ``gains`` has the columns gain (whole minutes) and n (trips). The
    outermost bars collect the few trips beyond them, so that single
    extreme trips do not squeeze the picture.
    """
    values = np.repeat(gains["gain"].to_numpy(), gains["n"].to_numpy())
    low, high = np.percentile(values, [1, 98])
    step = next((s for s in (1, 2, 5, 10) if (high - low) / s <= 32), 20)
    first = int(np.floor(min(low, 0) / step)) * step
    last = int(np.ceil((max(high, 5) + 1) / step)) * step
    starts = np.arange(first, last, step)
    place = np.clip((values - first) // step, 0, len(starts) - 1)
    count = np.bincount(place.astype(int), minlength=len(starts))
    share = count / len(values)

    def name(i, start):
        end = start + step - 1
        if i == 0:
            return f"{signed(end, 0)} Min. oder weniger"
        if i == len(starts) - 1:
            return f"{signed(start, 0)} Min. oder mehr"
        if step == 1:
            return f"{signed(start, 0)} Min."
        return f"{signed(start, 0)} bis {signed(end, 0)} Min."

    fig = go.Figure(go.Bar(
        x=starts + (step - 1) / 2, y=100 * share, width=step * 0.92,
        marker_color=[gain_colour(v) for v in starts + (step - 1) / 2],
        customdata=[[name(i, v), de(n, 0), de(100 * p)] for i, (v, n, p)
                    in enumerate(zip(starts, count, share))],
        hovertemplate="%{customdata[0]}: %{customdata[1]} Fahrten "
                      "(%{customdata[2]} %)<extra></extra>"))
    marks = sorted([(float(np.median(values)), "Median"),
                    (float(values.mean()), "Durchschnitt")])
    for (value, text), side in zip(marks, ("top left", "top right")):
        fig.add_vline(x=min(value, last - 0.5), line_dash="dot",
                      line_color="#555", annotation_text=text,
                      annotation_position=side)
    # Room above the tallest bar for the two labels.
    fig.update_yaxes(title="Anteil der Fahrten in %", gridcolor="#eee",
                     range=[0, 118 * share.max()])
    fig.update_xaxes(title="dazugekommene Minuten")
    fig = _layout(fig, 320)
    fig.update_layout(margin={"t": 30})
    return fig


SITE = "🚧"


def monthly_chart(rows, months, labels, sites=None):
    """Mean gain on one section per month, as bars.

    ``months`` are all months of the data, so that a month without trips
    shows up as a gap instead of disappearing. ``sites`` (optional) maps a
    month to a short text; those months get a construction sign.
    """
    rows = rows.set_index("month").reindex(months)
    mean = np.average(rows["gain"].dropna(),
                      weights=rows["n"].dropna()) if rows["n"].sum() else 0
    colours = [SPARSE if pd.isna(n) or n < MIN_TRIPS else gain_colour(g)
               for g, n in zip(rows["gain"], rows["n"])]
    fig = go.Figure(go.Bar(
        x=labels, y=rows["gain"], marker_color=colours,
        customdata=rows["n"].fillna(0).astype(int),
        hovertemplate="%{x}: %{y:+.1f} Min. (%{customdata} Fahrten)"
                      "<extra></extra>"))
    fig.add_hline(y=mean, line_dash="dot", line_color="#999",
                  annotation_text="Durchschnitt",
                  annotation_position="top left")
    if sites:
        top = np.nanmax(np.append(rows["gain"].to_numpy(dtype=float), 0))
        marked = [(lab, sites[m]) for m, lab in zip(months, labels)
                  if m in sites]
        fig.add_trace(go.Scatter(
            x=[lab for lab, _ in marked], y=[top * 1.12 + 0.5] * len(marked),
            mode="text", text=[SITE] * len(marked), textfont={"size": 18},
            hovertext=[f"Mögliche Baustelle: {t}" for _, t in marked],
            hoverinfo="text"))
    fig.update_yaxes(title="dazugekommen (Min.)", gridcolor="#eee")
    return _layout(fig, 280)


def network_animation(nets, stations, metric, focus=None):
    """The network month by month, with play button and slider on top.

    ``nets`` is a list of (label, network, sites) per month: the network
    like ``core.undirected`` returns it, and the possible construction
    sites of that month (columns lat, lon, hover and the line ends
    lat_a … lon_b). Every frame uses the same traces: the striped band
    under construction sites, grey for few trips, one per colour, the
    hover points and the construction signs. ``focus`` (optional, stations with lat/lon)
    zooms the map onto these stations and names them instead of the big
    cities – used for one connection.
    """
    width = 3 if focus is None else 6
    band = 11 if focus is None else 18
    lo, hi = RANGES[metric]
    edges = np.linspace(lo, hi, N_COLOURS + 1)
    unit = "Min." if metric == "gain" else "Min. je Stunde"

    def traces(net, sites):
        # Under the line of a possible construction site: a wide band
        # striped yellow and black, like a barrier.
        lat, lon = _line_coords(sites)
        out = [go.Scattergeo(lat=lat, lon=lon, mode="lines",
                             hoverinfo="skip",
                             line={"color": "#222", "width": band}),
               go.Scattergeo(lat=lat, lon=lon, mode="lines",
                             hoverinfo="skip",
                             line={"color": "#ffc400", "width": band,
                                   "dash": "dash"})]
        sparse = net[net["n"] < MIN_TRIPS]
        lat, lon = _line_coords(sparse)
        out.append(go.Scattergeo(lat=lat, lon=lon, mode="lines",
                                 line={"color": SPARSE, "width": 1},
                                 hoverinfo="skip"))
        enough = net[net["n"] >= MIN_TRIPS]
        bins = np.clip(np.digitize(enough[metric], edges) - 1, 0,
                       N_COLOURS - 1)
        for b in range(N_COLOURS):
            lat, lon = _line_coords(enough[bins == b])
            mid = (edges[b] + edges[b + 1]) / 2
            out.append(go.Scattergeo(
                lat=lat, lon=lon, mode="lines", hoverinfo="skip",
                line={"color": gain_colour(mid, metric), "width": width}))
        out.append(go.Scattergeo(
            lat=(net["lat_a"] + net["lat_b"]) / 2,
            lon=(net["lon_a"] + net["lon_b"]) / 2,
            mode="markers", marker={"size": 14, "opacity": 0},
            hovertext=[f"<b>{r.a} – {r.b}</b><br>{signed(getattr(r, metric))} "
                       f"{unit} ({de(r.n, 0)} Fahrten)"
                       for r in net.itertuples()],
            hoverinfo="text"))
        out.append(go.Scattergeo(
            lat=sites["lat"], lon=sites["lon"], mode="text",
            text=[SITE] * len(sites), textfont={"size": 24},
            hovertext=sites["hover"], hoverinfo="text"))
        return out

    _, first, first_sites = nets[0]
    fig = go.Figure(data=traces(first, first_sites))
    if focus is None:
        names = stations[stations["st"].isin(CITIES)]
        text, where = names["st"].map(CITIES), "top center"
        ranges = _germany()
    else:
        names = focus
        text = names["label"] if "label" in names else names["st"]
        where = "top right"
        ranges = _frame(focus["lat"], focus["lon"], aspect=MAP_ASPECT)
    fig.add_trace(go.Scattergeo(
        lat=names["lat"], lon=names["lon"], mode="markers+text",
        marker={"size": 4 if focus is None else 7, "color": "#555"},
        text=text, textposition=where,
        textfont={"size": 12, "color": "#333"}, hoverinfo="skip"))
    moving = list(range(N_COLOURS + 5))
    fig.frames = [go.Frame(data=traces(net, sites), traces=moving, name=label)
                  for label, net, sites in nets]
    step = {"frame": {"duration": 1500, "redraw": True},
            "transition": {"duration": 0}, "mode": "immediate"}
    # The controls lie on the map, on a pale strip at the bottom. The map
    # reaches a bit further south than needed, so that the strip covers
    # only that extra part and no line.
    lat_range, lon_range = ranges
    lat_range = [lat_range[0] - 0.15 * (lat_range[1] - lat_range[0]),
                 lat_range[1]]
    fig.update_layout(
        shapes=[{"type": "rect", "xref": "paper", "yref": "paper",
                 "x0": 0, "x1": 1, "ysizemode": "pixel", "yanchor": 0,
                 "y0": 0, "y1": CONTROLS, "layer": "above",
                 "fillcolor": "rgba(255,255,255,0.85)",
                 "line": {"width": 0}}],
        updatemenus=[{
            "type": "buttons", "direction": "left", "x": 0.0, "y": 0.0,
            "xanchor": "left", "yanchor": "bottom",
            "pad": {"b": CONTROLS - 42, "l": 8}, "font": {"size": 15},
            "bgcolor": "white",
            "buttons": [
                {"label": "▶ Abspielen", "method": "animate",
                 "args": [None, {**step, "fromcurrent": True}]},
                {"label": "❚❚ Pause", "method": "animate",
                 "args": [[None], {**step, "frame": {"duration": 0,
                                                     "redraw": False}}]}]}],
        sliders=[{
            "active": 0, "x": 0.0, "len": 1.0, "y": 0.0,
            "yanchor": "bottom", "pad": {"t": 0, "b": 4, "l": 12, "r": 12},
            "currentvalue": {"xanchor": "right",
                             "font": {"size": 18, "color": "#222"}},
            "steps": [{"label": label, "method": "animate",
                       "args": [[label], step]} for label, _, _ in nets]}])
    _geo(fig, lat_range, lon_range)
    fig.update_layout(hoverlabel={"bgcolor": "white", "font_size": 13},
                      dragmode="pan")
    return _layout(fig, None)


def weekly_chart(rows):
    """Mean gain on one section per calendar week."""
    rows = rows.sort_values("week")
    mean = np.average(rows["gain"], weights=rows["n"])
    fig = go.Figure()
    fig.add_hline(y=mean, line_dash="dot", line_color="#999",
                  annotation_text="Durchschnitt", annotation_position="right")
    fig.add_trace(go.Scatter(
        x=rows["week"], y=rows["gain"], mode="lines+markers",
        line_color="#444",
        marker={"color": [gain_colour(g) if n >= 10 else SPARSE
                          for g, n in zip(rows["gain"], rows["n"])],
                "size": 10, "line": {"color": "#444", "width": 1}},
        customdata=rows["n"],
        hovertemplate="Woche ab %{x|%d.%m.}: %{y:+.1f} Min. "
                      "(%{customdata} Fahrten)<extra></extra>"))
    fig.update_yaxes(title="dazugekommen (Min.)", gridcolor="#eee")
    fig.update_xaxes(tickformat="%d.%m.")
    return _layout(fig, 260)


def daily_chart(daily):
    """Recorded stops per day; days with a gap are marked."""
    colours = np.where(daily["gap"], "#b2182b", "#9e9ac8")
    fig = go.Figure(go.Bar(
        x=daily["day"], y=daily["stops"], marker_color=colours,
        hovertemplate="%{x|%d.%m.%Y}: %{y} Halte<extra></extra>"))
    fig.update_yaxes(title="erfasste Halte", gridcolor="#eee")
    fig.update_xaxes(tickformat="%d.%m.")
    return _layout(fig, 240)


def compare_chart(rows):
    """Arrival delay vs gain for a few sections (method page)."""
    fig = go.Figure()
    fig.add_trace(go.Bar(y=rows["name"], x=rows["arr_nach"], orientation="h",
                         name="Verspätung bei Ankunft (Durchschnitt)",
                         marker_color="#bdbdbd",
                         text=[de(v) for v in rows["arr_nach"]],
                         textposition="outside", cliponaxis=False))
    fig.add_trace(go.Bar(y=rows["name"], x=rows["gain"], orientation="h",
                         name="davon auf dem Abschnitt dazugekommen",
                         marker_color=[gain_colour(v) for v in rows["gain"]],
                         text=[signed(v) for v in rows["gain"]],
                         textposition="outside", cliponaxis=False))
    fig.update_layout(barmode="group")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Minuten", gridcolor="#eee")
    fig = _layout(fig, 90 + 70 * len(rows))
    fig.update_layout(showlegend=True, legend={"orientation": "h", "y": 1.2})
    return fig
