"""Plotly figures. No Streamlit code in here.

Colours: the line of the profile is coloured by the delay added on each
section, blue where trains usually catch up, yellow to red where delay is
added. Sections with fewer than 30 trips are grey and dashed. The estimate
from "now" to the goal is purple. Blue/red and purple stay distinguishable
with the common forms of colour blindness.
"""

import numpy as np
import pandas as pd
import plotly.colors as pc
import plotly.graph_objects as go

from core import MIN_TRIPS, QUANTILE_NAMES, chance

GAIN_SCALE = [[0.0, "#2c7bb6"], [0.2, "#92c5de"], [0.333, "#f6d55c"],
              [0.6, "#f4874b"], [1.0, "#b2182b"]]
GAIN_RANGE = (-2.0, 4.0)
SPARSE = "#b0b0b0"
ESTIMATE = "#6a3d9a"
BAND = "rgba(120, 120, 140, 0.18)"
FONT = {"family": "Source Sans Pro, sans-serif", "size": 13}


def gain_colour(gain):
    """Colour for a mean delay gain in minutes."""
    lo, hi = GAIN_RANGE
    share = float(np.clip((gain - lo) / (hi - lo), 0, 1))
    return pc.sample_colorscale(GAIN_SCALE, share)[0]


def _layout(fig, height):
    fig.update_layout(height=height, margin={"l": 10, "r": 10, "t": 10,
                                             "b": 10},
                      font=FONT, plot_bgcolor="white",
                      paper_bgcolor="rgba(0,0,0,0)", showlegend=False)
    return fig


def chance_bars(estimate, transfer):
    """B: probability of at most 5/10/15/30 minutes (and the transfer)."""
    limits = sorted(set((5, 10, 15, 30)) | ({transfer} if transfer else set()))
    probs = [estimate.prob_at_most(x) for x in limits]
    labels = [f"{x} Min." + (" (Umstieg)" if x == transfer else "")
              for x in limits]
    colours = [ESTIMATE if x == transfer else "#9e9ac8" for x in limits]
    fig = go.Figure(go.Bar(
        x=probs, y=labels, orientation="h", marker_color=colours,
        text=[chance(p) for p in probs], textposition="outside",
        hovertemplate="%{y}: %{text}<extra></extra>", cliponaxis=False))
    fig.update_xaxes(range=[0, 1.35], visible=False)
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, 60 + 42 * len(limits))


def profile_chart(stops, prof, start=None, estimate=None):
    """C: delay along all stops of the train, with the estimate on top.

    ``stops`` is the stop list, ``prof`` the profile indexed by station.
    """
    names = list(stops["st"])
    x = np.arange(len(names))
    get = lambda col: np.array([prof[col].get(s, np.nan) for s in names],
                               dtype=float)
    p10, p50, p90 = get("p10"), get("p50"), get("p90")
    n, run, dwell = get("n"), get("run_gain"), get("dwell_gain")
    n_run, cancel = get("n_run"), get("cancel_share")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[p90, p10[::-1]],
                             mode="lines", fill="toself", fillcolor=BAND,
                             line_width=0, hoverinfo="skip"))
    for i in range(1, len(names)):
        sparse = not (n_run[i] >= MIN_TRIPS) or np.isnan(run[i])
        fig.add_trace(go.Scatter(
            x=[i - 1, i], y=[p50[i - 1], p50[i]], mode="lines",
            line={"color": SPARSE if sparse else gain_colour(run[i]),
                  "width": 6, "dash": "dash" if sparse else "solid"},
            hoverinfo="skip"))
    hover = []
    for i, name in enumerate(names):
        planned = stops["arr_time"].iloc[i] or stops["dep_time"].iloc[i]
        lines = [f"<b>{name}</b> (planmäßig {planned})"]
        if n[i] >= 1:
            lines.append(f"Verspätung: typisch {p50[i]:.0f} Min., "
                         f"in 8 von 10 Fahrten {p10[i]:.0f} bis "
                         f"{p90[i]:.0f} Min.")
        if i > 0 and not np.isnan(run[i]):
            lines.append(f"Auf dem Weg hierher: {run[i]:+.1f} Min. im Schnitt")
        if not np.isnan(dwell[i]):
            lines.append(f"Beim Halt hier: {dwell[i]:+.1f} Min. im Schnitt")
        lines.append(f"Grundlage: {int(n[i]) if n[i] == n[i] else 0} Fahrten"
                     + (", zu wenige" if not n[i] >= MIN_TRIPS else ""))
        if cancel[i] > 0:
            lines.append(f"Halt fiel aus: {100 * cancel[i]:.0f} % der Fahrten")
        hover.append("<br>".join(lines))
    fig.add_trace(go.Scatter(
        x=x, y=p50, mode="markers",
        marker={"size": 9, "color": "white",
                "line": {"color": ["#333" if v >= MIN_TRIPS else SPARSE
                                   for v in n], "width": 2}},
        hovertext=hover, hoverinfo="text"))
    if estimate is not None:
        goal = start + len(estimate.stops)
        ex = np.arange(start, goal + 1)
        q = {name: np.r_[estimate.delay, estimate.stops[name]]
             for name in QUANTILE_NAMES}
        fig.add_trace(go.Scatter(
            x=np.r_[ex, ex[::-1]], y=np.r_[q["q90"], q["q10"][::-1]],
            mode="lines", fill="toself", fillcolor="rgba(106, 61, 154, 0.18)",
            line_width=0, hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=ex, y=q["q50"], mode="lines+markers",
            line={"color": ESTIMATE, "width": 3, "dash": "dot"},
            marker={"size": 7, "color": ESTIMATE},
            hovertext=[f"<b>{names[i]}</b><br>Schätzung ab jetzt: "
                       f"wahrscheinlich {m:.0f} Min.<br>4 von 5 Fällen: "
                       f"{lo:.0f} bis {hi:.0f} Min."
                       for i, m, lo, hi in zip(ex, q["q50"], q["q10"],
                                               q["q90"])],
            hoverinfo="text"))
        fig.add_annotation(x=start, y=estimate.delay, text="Sie sind hier",
                           showarrow=True, arrowhead=2, ax=0, ay=-40,
                           font={"color": ESTIMATE})
    fig.update_xaxes(tickvals=x, ticktext=names, tickangle=-40,
                     showgrid=False)
    fig.update_yaxes(title="Verspätung in Minuten", zeroline=True,
                     zerolinecolor="#999", gridcolor="#eee")
    return _layout(fig, 430)


def gain_legend():
    """Small horizontal colour key for the profile line."""
    values = np.linspace(*GAIN_RANGE, 7)
    fig = go.Figure(go.Bar(
        x=[1] * len(values), y=[""] * len(values), orientation="h",
        marker_color=[gain_colour(v) for v in values],
        text=[f"{v:+.0f}" for v in values], textposition="inside",
        insidetextanchor="middle", hoverinfo="skip"))
    fig.update_layout(barmode="stack", height=46,
                      margin={"l": 0, "r": 0, "t": 0, "b": 0},
                      paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", showlegend=False,
                      font=FONT)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def weekly_chart(rows):
    """Mean delay gain on one section per calendar week."""
    rows = rows.sort_values("week")
    mean = np.average(rows["gain"], weights=rows["n"])
    fig = go.Figure()
    fig.add_hline(y=mean, line_dash="dot", line_color="#999",
                  annotation_text="Durchschnitt", annotation_position="right")
    fig.add_trace(go.Scatter(
        x=rows["week"], y=rows["gain"], mode="lines+markers",
        line_color="#444",
        marker={"color": [gain_colour(g) for g in rows["gain"]], "size": 10,
                "line": {"color": "#444", "width": 1}},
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


def distance_chart(rows):
    """Average error by number of remaining stops: model vs rules."""
    frame = pd.DataFrame(rows)
    fig = go.Figure()
    styles = {"Verspätung bleibt gleich": "#bdbdbd",
              "plus üblicher Zuwachs": "#7f7f7f", "Modell": ESTIMATE}
    for name, colour in styles.items():
        fig.add_trace(go.Bar(x=frame["Halte"], y=frame[name], name=name,
                             marker_color=colour,
                             hovertemplate="%{x} Halte: %{y:.1f} Min."
                                           "<extra>" + name + "</extra>"))
    fig.update_layout(barmode="group")
    fig.update_xaxes(title="Halte bis zum Ziel")
    fig.update_yaxes(title="mittlerer Fehler (Min.)", gridcolor="#eee")
    fig = _layout(fig, 300)
    fig.update_layout(showlegend=True, legend={"orientation": "h", "y": 1.12})
    return fig


def reliability_chart(reliability):
    """Predicted vs observed share for 'at most x minutes'."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                             line={"color": "#bbb", "dash": "dot"},
                             hoverinfo="skip", showlegend=False))
    symbols = ["circle", "square", "diamond", "triangle-up"]
    for item, symbol in zip(reliability, symbols):
        bins = pd.DataFrame(item["bins"])
        fig.add_trace(go.Scatter(
            x=bins["predicted"], y=bins["observed"], mode="lines+markers",
            name=f"höchstens {item['x']} Min.",
            marker={"symbol": symbol, "size": 9}, customdata=bins["n"],
            hovertemplate="angezeigt %{x:.0%}, eingetreten %{y:.0%} "
                          "(%{customdata:,} Fälle)<extra></extra>"))
    fig.update_xaxes(title="angezeigte Wahrscheinlichkeit", range=[0, 1],
                     tickformat=".0%", gridcolor="#eee")
    fig.update_yaxes(title="tatsächlich eingetreten", range=[0, 1],
                     tickformat=".0%", gridcolor="#eee")
    fig = _layout(fig, 360)
    fig.update_layout(showlegend=True, legend={"orientation": "h", "y": 1.15})
    return fig
