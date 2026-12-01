"""Main page: one train, current delay in, arrival estimate out."""

from datetime import date

import numpy as np
import streamlit as st

import charts
from core import (MIN_TRIPS, WEEKDAYS, chance, clock, default_train,
                  estimate, load_model, load_tables, month_name, profile_of,
                  stops_of, train_labels, trips_behind)

GROUPS = {"alle": "Alle Tage", "werktags": "Mo–Fr", "wochenende": "Sa/So"}
METHOD_PAGE = "page_method.py"


def how(text):
    """Small 'Wie berechnet?' popover with a link to the method page."""
    with st.popover("Wie berechnet?", icon=":material/calculate:"):
        st.markdown(text)
        st.page_link(st.session_state["method_page"],
                     label="Ausführlich: So rechnen wir",
                     icon=":material/menu_book:")


def inputs(catalog):
    """Train, current stop, goal, delay, transfer time and weekday."""
    labels = train_labels(catalog)
    trains = list(labels.index)
    if "train" not in st.session_state:
        st.session_state["train"] = default_train(catalog)
    train = st.selectbox("Zug (Nummer eintippen zum Suchen)", trains,
                         key="train", format_func=lambda t: labels[t])
    stops = stops_of(catalog, train)
    names = list(stops["st"])
    default_from = names.index("Erfurt Hbf") if "Erfurt Hbf" in names[:-1] \
        else 0
    default_to = names.index("München Hbf") if "München Hbf" in names \
        else len(names) - 1
    col1, col2, col3, col4 = st.columns([3, 3, 3, 2])
    with col1:
        start = st.selectbox(
            "Ich bin jetzt in", range(len(names) - 1),
            index=default_from, key=f"start_{train}",
            format_func=lambda i: f"{names[i]} (ab {stops['dep_time'][i]})")
    with col2:
        later = list(range(start + 1, len(names)))
        goal = st.selectbox(
            "Mein Ziel", later,
            index=later.index(default_to) if default_to in later
            else len(later) - 1, key=f"goal_{train}_{start}",
            format_func=lambda i: f"{names[i]} (an {stops['arr_time'][i]})")
    with col3:
        delay = st.slider("Aktuelle Verspätung (Minuten)", 0, 120, 12,
                          key="delay",
                          help="So wie sie die DB-App gerade für die Abfahrt "
                               "an Ihrem jetzigen Halt anzeigt.")
    with col4:
        transfer = st.number_input(
            "Umstiegszeit am Ziel (Min.)", 0, 120, 15, step=1,
            key="transfer",
            help="Planmäßige Zeit bis zum Anschluss, wie in Ihrer Buchung. "
                 "0 = kein Umstieg.")
    with st.expander("Weitere Angaben"):
        weekday = st.selectbox("Reisetag", range(1, 8),
                               index=date.today().isoweekday() - 1,
                               key="weekday",
                               format_func=lambda d: WEEKDAYS[d - 1])
        group = st.radio("Verlauf zeigen für", list(GROUPS), horizontal=True,
                         key="group", format_func=GROUPS.get,
                         help="Ob ein Abschnitt kritisch wird, hängt von der "
                              "Auslastung ab, die an Werktagen anders ist als "
                              "am Wochenende.")
    return train, stops, start, goal, delay, transfer, weekday, group


def answer(est, stops, goal, transfer, n_trips, report):
    """A: one sentence with the likely arrival and the span."""
    g = est.goal
    planned = est.planned_arrival
    name = stops["st"].iloc[goal]
    st.markdown(
        f"### Ankunft in {name}: wahrscheinlich gegen "
        f"{clock(planned + g['q50'])} Uhr")
    st.markdown(
        f"In **vier von fünf Fällen zwischen {clock(planned + g['q10'])} "
        f"und {clock(planned + g['q90'])} Uhr**, planmäßig "
        f"{clock(planned)} Uhr. Das sind etwa {max(g['q50'], 0):.0f} Minuten "
        f"Verspätung (Spanne {g['q10']:.0f} bis {g['q90']:.0f}).")
    if transfer:
        p = est.prob_at_most(transfer)
        st.markdown(
            f"Ihr Anschluss mit **{transfer} Minuten** Umstiegszeit klappt "
            f"in **{chance(p)}** der Fälle, wenn der Anschlusszug pünktlich "
            f"fährt.")
    test = report["test"]
    how(f"""
**Wie die Uhrzeit entsteht:** Planmäßige Ankunft ({clock(planned)} Uhr) plus
geschätzte Verspätung am Ziel. „Wahrscheinlich“ ist der Mittelwert der
Schätzung im Sinne des **Medians**: In der Hälfte vergleichbarer Fahrten war
es weniger, in der Hälfte mehr ({g['q50']:.1f} Min.).

**Die Spanne** reicht vom 10-%- bis zum 90-%-Wert der Schätzung
({g['q10']:.1f} bis {g['q90']:.1f} Min.). Dazwischen liegen also 8 von 10
Fällen, „vier von fünf“. Auf dem Testmonat {month_name(report['months'][2])},
den das Modell nie gesehen hat, lagen tatsächlich
**{100 * test['coverage']:.0f} %** der echten Ankünfte in ihrer Spanne.

**Grundlage:** {n_trips} frühere Fahrten dieses Zuges mit bekannter
Verspätung an Ihrem Halt und am Ziel, dazu alle anderen Züge auf denselben
Abschnitten. Bei unter {MIN_TRIPS} Fahrten zeigen wir keine Schätzung.
""")


def bars(est, transfer):
    """B: probabilities for at most 5/10/15/30 minutes."""
    st.markdown("**Wie wahrscheinlich ist höchstens … Verspätung am Ziel?**")
    st.plotly_chart(charts.chance_bars(est, transfer), width="stretch",
                    config={"displayModeBar": False})
    g = est.goal
    example = 10
    p = est.prob_at_most(example)
    how(f"""
Das Modell liefert für das Ziel fünf Werte: 10 %, 25 %, 50 %, 75 % und 90 %
der Fälle liegen unter **{g['q10']:.1f} / {g['q25']:.1f} / {g['q50']:.1f} /
{g['q75']:.1f} / {g['q90']:.1f} Minuten**. Für „höchstens {example} Minuten“
suchen wir, zwischen welchen zwei Werten die {example} liegt, und lesen auf
der Geraden dazwischen ab: hier {100 * p:.0f} %.

Wir runden auf 5 %, weil genauere Angaben eine Genauigkeit vortäuschen
würden, die fünf Stützwerte nicht hergeben. Liegt eine Grenze unter dem
10-%-Wert, wissen wir nur „unter 10 %“, über dem 90-%-Wert nur „über 90 %“.
""")


def profile(stops, prof, start, est, group, report):
    """C: delay along all stops, with the estimate from here to the goal."""
    st.markdown("**So entwickelt sich die Verspätung dieses Zuges von Halt zu "
                "Halt**")
    st.plotly_chart(charts.profile_chart(stops, prof, start, est),
                    width="stretch", config={"displayModeBar": False})
    left, right = st.columns([2, 3])
    with left:
        st.caption("Farbe der Linie: so viele Minuten kommen auf dem "
                   "Abschnitt im Schnitt dazu (blau = wird aufgeholt). "
                   "Grau gestrichelt: unter 30 Fahrten.")
        st.plotly_chart(charts.gain_legend(), width="stretch",
                        config={"displayModeBar": False, "staticPlot": True})
    with right:
        st.caption("Graue Fläche: 8 von 10 früheren Fahrten lagen darin, "
                   "schwarze Punkte: typischer Wert (Median). Lila: die "
                   "Schätzung ab Ihrem Halt. Über die Punkte fahren zeigt "
                   "Details.")
    months = ", ".join(month_name(m) for m in report["months"])
    how(f"""
**Verspätung an einem Halt** = tatsächliche minus planmäßige Ankunft (am
ersten Halt: Abfahrt). Für jeden Halt nehmen wir alle früheren Fahrten dieses
Zuges ({months}, Auswahl: {GROUPS[group]}) und zeigen den **Median** (Punkt)
und den Bereich vom 10-%- bis 90-%-Wert (graue Fläche).

**Zuwachs auf einem Abschnitt** = Verspätung bei Ankunft hier minus
Verspätung bei Abfahrt am vorherigen Halt, gemittelt über alle Fahrten. Ein
Beispiel: ab Erfurt mit 12 Minuten, an Nürnberg mit 15 Minuten, also 3 Minuten
Zuwachs. Das zeigt, **wo** Verspätung sichtbar wird, nicht **warum**: Wartet
ein Zug vor dem Bahnhof auf ein freies Gleis, zählt das zum Abschnitt davor.
""")
    sections = [(stops["st"].iloc[i - 1], stops["st"].iloc[i])
                for i in range(1, len(stops))]
    with st.expander("Einen Abschnitt im Wochenverlauf ansehen"):
        pick = st.selectbox("Abschnitt", range(len(sections)),
                            format_func=lambda i: " → ".join(sections[i]),
                            key="section")
        rows = st.session_state["tables"]["weekly"]
        rows = rows[(rows["von"] == sections[pick][0])
                    & (rows["nach"] == sections[pick][1])]
        if rows.empty:
            st.info("Für diesen Abschnitt gibt es keine Wochenwerte.")
        else:
            st.plotly_chart(charts.weekly_chart(rows), width="stretch",
                            config={"displayModeBar": False})
            st.caption(
                "Alle Fernzüge auf diesem Abschnitt, je Kalenderwoche. "
                "Ein Ausschlag über mehrere Wochen kann eine Baustelle sein; "
                "die Daten enthalten die Ursache aber nicht.")


def render():
    """Draw the page."""
    tables = load_tables()
    st.session_state["tables"] = tables
    report = tables["report"]
    st.title("Wann komme ich an?")
    st.markdown("Ihr Fernzug ist verspätet. Geben Sie ein, wo Sie gerade sind "
                "und wie spät der Zug ist: Sie sehen, wann Sie wahrscheinlich "
                "ankommen und wie sicher das ist.")
    train, stops, start, goal, delay, transfer, weekday, group = \
        inputs(tables["catalog"])
    prof = profile_of(tables["profile"], train, group)
    prof_all = profile_of(tables["profile"], train, "alle")
    n_trips = trips_behind(prof_all, stops, start, goal)
    est = None
    if n_trips >= MIN_TRIPS:
        est = estimate(load_model(), stops, start, goal, delay, weekday)
    st.session_state["selection"] = {
        "train": train, "start": start, "goal": goal, "delay": delay,
        "transfer": transfer, "weekday": weekday, "group": group,
        "n_trips": n_trips, "estimate": est}
    st.divider()
    if est is None:
        st.warning(
            f"Für diesen Zug gibt es zwischen Ihrem Halt und dem Ziel nur "
            f"{n_trips} frühere Fahrten. Unter {MIN_TRIPS} zeigen wir keine "
            f"Schätzung, weil sie zu unsicher wäre. Unten sehen Sie, wie der "
            f"Zug bisher lief.")
    else:
        left, right = st.columns([1, 1], gap="large")
        with left:
            answer(est, stops, goal, transfer, n_trips, report)
        with right:
            bars(est, transfer)
    st.divider()
    profile(stops, prof, start, est, group, report)
    st.caption(
        f"Grundlage: {np.nansum(prof_all['n'].get(stops['st'].iloc[0], 0)):.0f}"
        f" erfasste Fahrten dieses Zuges, "
        f"{', '.join(month_name(m) for m in report['months'])}. "
        "Der Demonstrator kennt keine Baustellen, Sonderfahrpläne oder "
        "aktuellen Störungen.")
