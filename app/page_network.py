"""Main page: where in the network does delay arise, and when?"""

import numpy as np
import pandas as pd
import streamlit as st

import charts
from core import (BANDS, GROUPS, METRICS, MIN_TRIPS, de, destinations,
                  load_tables, month_rows, month_short, percent, period,
                  ranking, route_groups, sections_for, short, signed,
                  site_flags, site_text, sites_for_map, stations_served,
                  undirected, SITE_JUMP)

YEAR, MONTHS = "year", "months"
VIEWS = {YEAR: "Ganzes Jahr", MONTHS: "Monat für Monat"}

WHOLE = "— ganzes Netz —"

# Every map sits in a box as high as the browser window (minus the bar at
# the top), so that the whole map - and in the month film the slider on
# it - is on screen at once, whatever the screen size.
MAP_CSS = """<style>
div[class*="st-key-map_"] {
    flex: 0 0 auto !important;
    /* window height, but on narrow (phone) screens not much taller
       than wide, so the map does not float in empty space */
    height: max(360px, min(calc(100dvh - 4.5rem), 135vw)) !important;
}
div[class*="st-key-map_"] .stElementContainer,
div[class*="st-key-map_"] [data-testid="stFullScreenFrame"],
div[class*="st-key-map_"] [data-testid="stPlotlyChart"] {
    height: 100% !important;
}
</style>"""
MAP_CONFIG = {"displayModeBar": False, "scrollZoom": True}


def show_map(fig, key):
    """Draw a map figure in a box that fills the browser window."""
    with st.container(key=f"map_{key}"):
        st.plotly_chart(fig, width="stretch", height="stretch",
                        config=MAP_CONFIG)


def how(text):
    """Small 'Wie berechnet?' popover with a link to the method page."""
    with st.popover("Wie berechnet?", icon=":material/calculate:"):
        st.markdown(text)
        st.page_link(st.session_state["method_page"],
                     label="Ausführlich: So rechnen wir",
                     icon=":material/menu_book:")


def controls(catalog):
    """Origin, goal and the filters."""
    col1, col2, col3, col4, col5 = st.columns([3, 3, 2, 3, 3])
    with col1:
        origin = st.selectbox("Von", [WHOLE] + stations_served(catalog),
                              key="origin")
    with col2:
        if origin == WHOLE:
            goal = st.selectbox("Nach", [WHOLE], disabled=True, key="goal0")
        else:
            options = destinations(catalog, origin)
            default = options.index("München Hbf") \
                if "München Hbf" in options else 0
            goal = st.selectbox("Nach (ohne Umsteigen erreichbar)", options,
                                index=default, key=f"goal_{origin}")
    with col3:
        group = st.selectbox("Tage", list(GROUPS), format_func=GROUPS.get,
                             key="group")
    with col4:
        band = st.selectbox("Uhrzeit (Abfahrt)", list(BANDS),
                            format_func=BANDS.get, key="band")
    with col5:
        metric = st.radio("Farbe zeigt", list(METRICS),
                          format_func=METRICS.get, key="metric",
                          help="„Je Stunde Fahrt“ gleicht aus, dass auf "
                               "langen Abschnitten ohne Halt mehr Zeit "
                               "ist, Verspätung zu sammeln.")
    left, right = st.columns([2, 3])
    with left:
        view = st.segmented_control(
            "Zeitraum", list(VIEWS), format_func=VIEWS.get, default=YEAR,
            key="view",
            help="„Monat für Monat“ spielt das Netz – oder bei einer "
                 "gewählten Verbindung deren Strecke – als Film ab: So "
                 "sieht man, wo es nur zeitweise schlecht lief, etwa "
                 "während einer Baustelle.") or YEAR
    with right:
        temporary = st.toggle("Auch zeitweise befahrene Abschnitte zeigen "
                              "(oft Umleitungen bei Baustellen)",
                              key="temporary")
    if origin == WHOLE:
        origin = goal = None
    return origin, goal, group, band, metric, temporary, view


def ranking_table(rows, metric):
    """Top sections as a small table with German number format."""
    unit = " Min." if metric == "gain" else " /Std."
    table = pd.DataFrame({
        "Abschnitt": rows["von"] + " → " + rows["nach"],
        "dazu": rows[metric].map(lambda v: signed(v) + unit),
        "≥ 5 Min.": rows["share_plus5"].map(percent),
        "Fahrten": rows["n"].map(lambda v: de(v, 0)),
    })
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={
                     "dazu": st.column_config.TextColumn(
                         "dazu", help="So viel Verspätung kam auf dem "
                         "Abschnitt im Schnitt dazu" + (
                             "." if metric == "gain" else
                             ", je Stunde planmäßiger Fahrzeit.")),
                     "≥ 5 Min.": st.column_config.TextColumn(
                         "≥ 5 Min.", help="Anteil der Fahrten, bei denen "
                         "5 Minuten oder mehr dazukamen. Hilft zu sehen, "
                         "ob wenige sehr schlechte Fahrten den Schnitt "
                         "hochziehen."),
                 })


def network_side(rows, metric, report, temporary):
    """Below the map in network mode: where does delay arise most?"""
    label = METRICS[metric]
    st.markdown(f"**Hier kommt am meisten Verspätung dazu** ({label})")
    top = ranking(rows, metric, regular=True)
    ranking_table(top, metric)
    first = top.iloc[0]
    days = report["n_days"]
    how(f"""
**Zuwachs auf einem Abschnitt** = Verspätung bei Ankunft am nächsten Halt
minus Verspätung bei Abfahrt am Halt davor, gemittelt über alle Fahrten.

Beispiel: Auf **{first['von']} → {first['nach']}** waren die Züge bei Abfahrt
im Schnitt {de(first['dep_von'])} Minuten zu spät und bei Ankunft
{de(first['arr_nach'])} Minuten. Dazugekommen sind also
**{signed(first['gain'])} Minuten** ({de(first['n'], 0)} Fahrten). Die
Fahrzeit beträgt planmäßig {de(first['plan_min'], 0)} Minuten, das sind
{signed(first['per_hour'])} Minuten je Stunde.

In der Liste stehen nur Abschnitte mit mindestens {MIN_TRIPS} Fahrten, die an
mindestens der Hälfte der {days} Tage befahren wurden.
""")
    if not temporary:
        temp = ranking(rows, metric, regular=False, top=5)
        if not temp.empty:
            with st.expander("Zeitweise befahrene Abschnitte mit viel "
                             "Zuwachs"):
                st.caption("Diese Abschnitte wurden nur an wenigen Tagen "
                           "befahren, oft als Umleitung während einer "
                           "Baustelle. Auf der Karte sind sie erst mit dem "
                           "Schalter oben zu sehen.")
                ranking_table(temp, metric)
                st.caption("Tage befahren: " + ", ".join(
                    f"{r.von} → {r.nach}: {r.n_days}"
                    for r in temp.itertuples()))


def trains_word(n):
    """'1 Zug', '3 Züge'."""
    return f"{n} Zug" if n == 1 else f"{n} Züge"


def connection(origin, goal, tables, group, band, net_rows):
    """Connection mode: the ways from origin to goal and the chosen one.

    Trains are combined by the way they run, whatever their number.
    Returns the trains, all ways, the chosen way and the route frame for
    the map (or Nones).
    """
    trains, ways = route_groups(tables, origin, goal, group, band)
    if not ways:
        when = "" if band == "alle" else f" mit Abfahrt {BANDS[band]}"
        st.info(f"Für diese Verbindung gibt es keinen Fernzug ohne Umstieg"
                f"{when} mit erfassten Fahrten.")
        return None, None, None, None
    labels = {i: f"{w['label']} · {trains_word(w['n_trains'])} · ab "
                 f"{w['first']}" + (f"–{w['last']}"
                                     if w["last"] != w["first"] else "")
                 + f" · {de(w['n'], 0)} Fahrten"
              for i, w in enumerate(ways)}
    title = (f"{len(ways)} Wege ohne Umstieg ({trains_word(len(trains))}) – "
             f"einer wird auf der Karte gezeigt" if len(ways) > 1 else
             f"1 Weg ohne Umstieg ({trains_word(len(trains))}) – er wird auf "
             f"der Karte gezeigt")
    pick = st.selectbox(title, list(labels), format_func=labels.get,
                        key=f"way_{origin}_{goal}_{group}_{band}")
    way = ways[pick]
    steps = way["steps"]
    coords = tables["stations"].set_index("st")
    allnet = net_rows.set_index(["von", "nach"])
    route = steps[steps["kind"] == "run"].copy()
    route["a"], route["b"] = route["von"], route["nach"]
    for end in ("a", "b"):
        route[f"lat_{end}"] = route[end].map(coords["lat"])
        route[f"lon_{end}"] = route[end].map(coords["lon"])
    hover = []
    for r in route.itertuples():
        text = (f"<b>{r.a} → {r.b}</b><br>Züge auf diesem Weg: "
                f"{signed(r.value)} Min. im Schnitt ({r.n} Fahrten)")
        if r.n < MIN_TRIPS:
            text += f"<br><i>unter {MIN_TRIPS} Fahrten – unsicher</i>"
        if (r.a, r.b) in allnet.index:
            other = allnet.loc[(r.a, r.b)]
            text += (f"<br>alle Fernzüge: {signed(other['gain'])} Min. "
                     f"({de(other['n'], 0)} Fahrten)")
        hover.append(text)
    route["hover"] = hover
    return trains, ways, way, route


def connection_side(trains, ways, way, group, band):
    """Right column in connection mode: one sentence and all ways."""
    steps = way["steps"]
    origin = steps["nach"].iloc[0]
    goal = steps["nach"].iloc[-1]
    runs = steps[steps["kind"] == "run"]
    worst = runs.loc[runs["value"].idxmax()] if not runs.empty else None
    st.markdown(f"#### {short(origin)} → {short(goal)} {way['label']}")
    one = way["n_trains"] == 1
    who = ("Der Zug auf diesem Weg fährt" if one else
           f"Die {way['n_trains']} Züge auf diesem Weg fahren")
    text = (f"{who} in {origin} im Schnitt mit "
            f"**{de(way['dep_mean'])} Minuten** Verspätung ab und "
            f"{'kommt' if one else 'kommen'} in {goal} mit "
            f"**{de(way['arr_mean'])} Minuten** an. ")
    if way["added"] >= 0:
        text += f"Unterwegs kommen also **{de(way['added'])} Minuten** dazu."
    else:
        text += (f"Unterwegs werden also **{de(-way['added'])} Minuten** "
                 f"aufgeholt.")
    if worst is not None and worst["value"] > 0.5:
        text += (f" Am meisten Verspätung kommt auf dem Abschnitt "
                 f"**{worst['von']} → {worst['nach']}** dazu "
                 f"({signed(worst['value'])} Minuten"
                 + (f", aber nur {int(worst['n'])} Fahrten"
                    if worst["n"] < MIN_TRIPS else "") + ").")
    st.markdown(text)
    st.caption(f"Grundlage: {de(way['n'], 0)} Fahrten "
               f"({GROUPS[group]}, Abfahrt {BANDS[band]}). Welche Nummer ein "
               f"Zug trägt, spielt keine Rolle: Zusammengefasst sind alle "
               f"Züge, die diesen Weg fahren.")
    if len(ways) > 1:
        st.markdown("**Alle Wege ohne Umstieg im Vergleich**")
        table = pd.DataFrame({
            "Weg": [w["label"] for w in ways],
            "Züge": [w["n_trains"] for w in ways],
            "Fahrten": [w["n"] for w in ways],
            "Ø ab": [de(w["dep_mean"]) for w in ways],
            "dazu": [signed(w["added"]) for w in ways],
            "Ø an": [de(w["arr_mean"]) for w in ways],
        })
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption("Ø ab / Ø an: durchschnittliche Verspätung in Minuten bei "
                   "Abfahrt und Ankunft.")
    mine = trains[trains["train"].isin(way["trains"])]
    with st.expander(f"Welche Züge fahren diesen Weg? "
                     f"({trains_word(len(mine))})"):
        st.dataframe(pd.DataFrame({
            "Zug": mine["train"], "ab": mine["ab"], "an": mine["an"],
            "Fahrten": mine["n"], "Ø ab": mine["dep_mean"].map(de),
            "Ø an": mine["arr_mean"].map(de)}),
            hide_index=True, width="stretch")


def waterfall(way):
    """Below the map: how the delay builds up, step by step."""
    steps, measured = way["steps"], way["measured"]
    st.markdown(f"**So baut sich die Verspätung auf dem Weg "
                f"{way['label']} auf** – Halt für Halt")
    st.plotly_chart(charts.route_waterfall(steps, measured),
                    width="stretch", config={"displayModeBar": False})
    total = steps["value"].sum()
    first = steps.iloc[0]
    run = steps[steps["kind"] == "run"].iloc[0]
    how(f"""
Der erste graue Balken ist die Verspätung, mit der die Züge **abfahren**
({de(first['value'])} Min. im Schnitt). Jeder weitere Balken zeigt, was
**dazukommt**:

- auf der Fahrt zwischen zwei Halten, z. B. {run['label']}:
  Verspätung bei Ankunft minus Verspätung bei Abfahrt, im Schnitt
  {signed(run['value'])} Min.,
- beim Halten an einem Bahnhof: Verspätung bei Abfahrt minus Verspätung
  bei Ankunft (zu langer Halt = Plus, kürzerer Halt als geplant = Minus).

Gezeigt werden nur Halte, an denen fast alle Züge dieses Wegs halten.
Hält nur ein Teil der Züge irgendwo (etwa in Siegburg), steckt dieser Halt
im Abschnitt drumherum.

Rot heißt, es kommt Verspätung dazu, blau heißt, sie wird aufgeholt.
Schraffierte Balken beruhen auf weniger als {MIN_TRIPS} Fahrten und sind
deshalb unsicher.
Zusammen ergibt das **{de(total)} Minuten** am Ziel. Gemessen wurden im
Schnitt {de(measured)} Minuten. Der kleine Unterschied entsteht, weil
nicht jeder Zug an jedem gezeigten Halt hält und bei einzelnen Fahrten ein
Wert fehlt.
""")


def way_months(tables, way):
    """Below the waterfall: the way's sections month by month."""
    runs = way["steps"][way["steps"]["kind"] == "run"][["von", "nach"]]
    mo = tables["monthly"].merge(runs, on=["von", "nach"])
    if mo.empty:
        return
    months = tables["report"]["months"]
    per = mo.groupby("month").agg(gain=("gain", "sum"), n=("n", "min"))
    per = per.reset_index()
    st.markdown(f"**Der Weg {way['label']} über das Jahr**")
    st.plotly_chart(charts.monthly_chart(per, months,
                                         [month_short(m) for m in months]),
                    width="stretch", config={"displayModeBar": False})
    st.caption("Summe der Minuten, die auf den Abschnitten dieses Wegs "
               "dazukamen, je Monat. Gezählt sind hier alle Fernzüge auf "
               "diesen Abschnitten, nicht nur die Züge dieses Wegs – die "
               "Werte liegen deshalb etwas neben dem Wasserfall oben. Ein "
               "hoher Balken zeigt einen Monat, in dem es auf der Strecke "
               "schlecht lief.")


def section_detail(tables, default, metric, flags):
    """Bottom: one section by time of day, weekday/weekend and week."""
    sec = tables["sections"]
    whole = sec[(sec["grp"] == "alle") & (sec["band"] == "alle")
                & (sec["n"] >= MIN_TRIPS)].sort_values(["von", "nach"])
    keys = list(zip(whole["von"], whole["nach"]))
    index = keys.index(default) if default in keys else 0
    st.markdown("**Wann kommt auf einem Abschnitt Verspätung dazu?**")
    pick = st.selectbox("Abschnitt", range(len(keys)), index=index,
                        format_func=lambda i: " → ".join(keys[i]),
                        key=f"section_{default}")
    von, nach = keys[pick]
    rows = sec[(sec["von"] == von) & (sec["nach"] == nach)]
    left, right = st.columns(2, gap="large")
    with left:
        st.caption("Nach Uhrzeit der Abfahrt, Werktag und Wochenende")
        st.plotly_chart(charts.band_chart(rows, metric), width="stretch",
                        config={"displayModeBar": False})
    with right:
        st.caption("Monat für Monat (alle Tage, ganzer Tag)")
        months = tables["report"]["months"]
        mo = tables["monthly"]
        mo = mo[(mo["von"] == von) & (mo["nach"] == nach)]
        mine = flags[(flags["von"] == von) & (flags["nach"] == nach)]
        sites = {r["month"]: site_text(r) for _, r in mine.iterrows()}
        st.plotly_chart(charts.monthly_chart(mo, months,
                                             [month_short(m) for m in months],
                                             sites),
                        width="stretch", config={"displayModeBar": False})
    with st.expander("Feiner: Woche für Woche"):
        week = tables["weekly"]
        week = week[(week["von"] == von) & (week["nach"] == nach)]
        st.plotly_chart(charts.weekly_chart(week), width="stretch",
                        config={"displayModeBar": False})
    one = rows[(rows["grp"] == "alle") & (rows["band"] == "alle")].iloc[0]
    st.caption(
        f"Insgesamt {de(one['n'], 0)} Fahrten an {one['n_days']} Tagen. In "
        f"{percent(one['share_plus5'])} der Fahrten kamen 5 Minuten oder mehr "
        f"dazu, in {percent(one['share_minus2'])} wurden mindestens 2 Minuten "
        f"aufgeholt. Ein Ausschlag über einen oder mehrere Monate kann eine "
        f"Baustelle sein – die Ursache steht nicht in den Daten.")


def month_film(tables, metric, temporary, flags):
    """The network as a film over the months, with play button."""
    months = tables["report"]["months"]
    nets = []
    for month in months:
        rows = month_rows(tables, month)
        if not temporary:
            rows = rows[rows["regular"]]
        nets.append((month_short(month), undirected(rows, tables["stations"]),
                     sites_for_map(flags, month, tables["stations"])))
    show_map(charts.network_animation(nets, tables["stations"], metric),
             "film")
    st.plotly_chart(charts.gain_legend(metric), width="stretch",
                    config={"displayModeBar": False, "staticPlot": True})
    st.caption(
        f"„Abspielen“ zeigt die Monate nacheinander, am Regler lässt sich ein "
        f"Monat direkt wählen. Gezeigt werden alle Tage und Uhrzeiten des "
        f"Monats; die Auswahl „Tage“ und „Uhrzeit“ gilt hier nicht. Grau: "
        f"unter {MIN_TRIPS} Fahrten in diesem Monat. {charts.SITE} und "
        f"gelb-schwarzer Rand = **hier könnte eine Baustelle sein**: In diesem Monat kamen mindestens "
        f"{de(SITE_JUMP, 0)} Minuten mehr dazu als in einem üblichen Monat "
        f"des Abschnitts, oder es fuhr nicht einmal ein Viertel der üblichen "
        f"Züge. Ob es wirklich eine Baustelle war, steht nicht in den Daten.")


def readable_names(points, first, last):
    """Names for the stops on a zoomed map, without overlaps: start and
    goal always, the others busiest first if there is room."""
    order = sorted(points.itertuples(), key=lambda r: (
        r.st not in (first, last), -r.n_trips))
    kept, labels = [], {}
    for r in order:
        close = any(abs(r.lat - k.lat) < 0.18 and abs(r.lon - k.lon) < 0.9
                    for k in kept)
        labels[r.st] = "" if close else r.st
        if not close:
            kept.append(r)
    return points["st"].map(labels)


def way_film(tables, way, metric, flags):
    """Connection mode, month by month: only the sections of the chosen
    way, zoomed in, with play button and construction signs."""
    runs = way["steps"][way["steps"]["kind"] == "run"][["von", "nach"]]
    mine = flags.merge(runs, on=["von", "nach"])
    nets = []
    for month in tables["report"]["months"]:
        rows = month_rows(tables, month).merge(runs, on=["von", "nach"])
        nets.append((month_short(month), undirected(rows, tables["stations"]),
                     sites_for_map(mine, month, tables["stations"])))
    stops = pd.unique(pd.concat([runs["von"], runs["nach"]]))
    focus = tables["stations"][tables["stations"]["st"].isin(stops)].copy()
    focus["label"] = readable_names(focus, stops[0], stops[-1])
    st.markdown(f"**Der Weg {way['label']} Monat für Monat**")
    show_map(charts.network_animation(nets, tables["stations"], metric,
                                      focus=focus), "way_film")
    st.plotly_chart(charts.gain_legend(metric), width="stretch",
                    config={"displayModeBar": False, "staticPlot": True})
    st.caption(
        f"„Abspielen“ zeigt die Monate nacheinander, am Regler lässt sich ein "
        f"Monat direkt wählen. Gezeigt sind die Abschnitte dieses Wegs mit "
        f"allen Fernzügen, die dort fahren (nicht nur den Zügen dieses Wegs), "
        f"an allen Tagen und zu jeder Uhrzeit; „Tage“ und „Uhrzeit“ gelten "
        f"hier nicht. Grau: unter {MIN_TRIPS} Fahrten in dem Monat. "
        f"{charts.SITE} und gelb-schwarzer Rand = **hier könnte eine "
        f"Baustelle sein** (Regel wie bei "
        f"der Netzkarte, Ursache steht nicht in den Daten).")


def month_trend(flags):
    """Table: the possible construction sites, worst first."""
    rows = flags.copy()
    rows["order"] = (rows["kind"] == "late").astype(int)
    rows["size"] = (rows["gain"].fillna(0) - rows["usual_gain"].fillna(0)) \
        .where(rows["kind"] == "late", 1 - rows["n"] / rows["usual_n"])
    rows = rows.sort_values(["order", "size"], ascending=False)
    st.markdown(f"**{charts.SITE} Hier könnte eine Baustelle gewesen sein** "
                f"({len(rows)} Fälle auf "
                f"{rows.groupby(['von', 'nach']).ngroups} Abschnitten)")
    st.dataframe(pd.DataFrame({
        "Abschnitt": rows["von"] + " → " + rows["nach"],
        "Monat": rows["month"].map(month_short),
        "Auffällig": np.where(rows["kind"] == "late",
                              "viel mehr Verspätung", "kaum Züge"),
        "In dem Monat": rows.apply(site_text, axis=1),
    }), hide_index=True, width="stretch", height=300)
    st.caption("Wählen Sie einen Abschnitt unten aus, um seinen ganzen "
               "Monatsverlauf zu sehen.")
    late = rows[rows["kind"] == "late"]
    return (late.iloc[0]["von"], late.iloc[0]["nach"]) if not late.empty \
        else None


def render():
    """Draw the page."""
    tables = load_tables()
    report = tables["report"]
    st.html(MAP_CSS)
    st.title("Wo entsteht Verspätung im Fernverkehr?")
    st.markdown(
        f"Jede Linie ist ein Abschnitt zwischen zwei Halten. Die Farbe zeigt, "
        f"wie viel Verspätung **dort dazukommt** – nicht, wie viel ein Zug "
        f"schon mitbringt. Grundlage: alle ICE, IC und EC, {period(report)}. "
        f"Wählen Sie oben eine Verbindung, um nur diese zu sehen.")
    origin, goal, group, band, metric, temporary, view = \
        controls(tables["catalog"])
    rows = sections_for(tables["sections"], group, band)
    if not temporary:
        rows = rows[rows["regular"]]
    net = undirected(rows, tables["stations"])
    route = way = trains = ways = None
    default_section = None
    if origin:
        trains, ways, way, route = connection(origin, goal, tables, group,
                                              band, rows)
    flags = site_flags(tables)
    if view == MONTHS and origin:
        if way is None:
            return
        way_film(tables, way, metric, flags)
        st.divider()
        connection_side(trains, ways, way, group, band)
        st.divider()
        way_months(tables, way)
        runs = way["steps"][way["steps"]["kind"] == "run"]
        worst = runs.loc[runs["value"].idxmax()]
        st.divider()
        section_detail(tables, (worst["von"], worst["nach"]), metric, flags)
        return
    if view == MONTHS:
        month_film(tables, metric, temporary, flags)
        st.divider()
        default_section = month_trend(flags)
        st.divider()
        section_detail(tables, default_section, metric, flags)
        return
    show_map(charts.network_map(net, tables["stations"], metric, route,
                                faded=route is not None), "year")
    st.plotly_chart(charts.gain_legend(metric if route is None
                                       else "gain"),
                    width="stretch",
                    config={"displayModeBar": False, "staticPlot": True})
    if route is None:
        st.caption(f"Farbe: {METRICS[metric]}, beide Fahrtrichtungen "
                   f"zusammen. Dicke Linien: viel befahren, dünne: über "
                   f"{charts.LONG_SECTION} Minuten ohne Halt. Grau: unter "
                   f"{MIN_TRIPS} Fahrten. Linien sind gerade Verbindungen "
                   f"zwischen den Halten, nicht der echte Gleisverlauf. "
                   f"Mausrad zoomt, Ziehen verschiebt, Doppelklick setzt "
                   f"zurück.")
        st.divider()
        network_side(rows, metric, report, temporary)
        top = ranking(rows, metric, regular=True)
        default_section = (top.iloc[0]["von"], top.iloc[0]["nach"])
    else:
        st.caption(f"Farbe der Verbindung: Minuten, die bei den Zügen "
                   f"dieses Wegs auf dem Abschnitt dazukommen. Blasser und "
                   f"schmaler: unter {MIN_TRIPS} Fahrten, also unsicher. "
                   f"Im Hintergrund blass: das ganze Netz.")
        if way is not None:
            st.divider()
            connection_side(trains, ways, way, group, band)
            st.divider()
            waterfall(way)
            way_months(tables, way)
            runs = way["steps"][way["steps"]["kind"] == "run"]
            worst = runs.loc[runs["value"].idxmax()]
            default_section = (worst["von"], worst["nach"])
    st.divider()
    section_detail(tables, default_section, metric, flags)
