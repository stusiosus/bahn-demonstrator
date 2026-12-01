"""Method page: how every number on the main page is computed.

All numbers on this page are read from ``report.json`` and from the
current selection on the main page, so the text always matches the data.
"""

import numpy as np
import pandas as pd
import streamlit as st

import charts
from core import (MIN_TRIPS, QUANTILE_NAMES, WEEKDAYS, clock, de,
                  default_train, estimate, load_model, load_tables,
                  month_name, percent, profile_of, prob_at_most, stops_of,
                  trips_behind)


def current_selection(tables):
    """Selection from the main page, or the default example."""
    sel = st.session_state.get("selection")
    if sel and sel.get("estimate") is not None:
        return sel
    catalog = tables["catalog"]
    train = default_train(catalog)
    stops = stops_of(catalog, train)
    names = list(stops["st"])
    start = names.index("Erfurt Hbf") if "Erfurt Hbf" in names else 0
    goal = names.index("München Hbf") if "München Hbf" in names \
        else len(names) - 1
    est = estimate(load_model(), stops, start, goal, 12, 1)
    prof = profile_of(tables["profile"], train, "alle")
    return {"train": train, "start": start, "goal": goal, "delay": 12,
            "transfer": 15, "weekday": 1, "group": "alle",
            "n_trips": trips_behind(prof, stops, start, goal),
            "estimate": est}


def section_data(report, daily):
    """1. Where the data comes from and how it is cleaned."""
    data = pd.DataFrame(report["data"])
    months = report["months"]
    st.header("1. Daten: woher sie kommen und was wir damit machen")
    st.markdown(f"""
**Quelle** ist der öffentliche Datensatz *Deutsche Bahn Data* von piebro auf
Hugging Face (Lizenz CC BY 4.0). Ein privates Projekt fragt dafür mehrmals am
Tag die offizielle Fahrplan-Schnittstelle der Bahn ab und speichert, was sie
meldet. **Eine Zeile ist ein Halt eines Zuges**: geplante und tatsächliche
Ankunft und Abfahrt, ob der Halt ausfiel, Zugart und Zugnummer und die
Position des Halts in der Fahrt.

**Welche Monate:** Im Demonstrator nutzen wir drei ganze Monate, jeden für
genau eine Aufgabe (mehr dazu in Abschnitt 4):
{month_name(months[0])} zum Lernen, {month_name(months[1])} zum Nachjustieren,
{month_name(months[2])} zum Testen. Alle drei zusammen sind die „früheren
Fahrten“ im Verlaufsbild. Das Exposé plant für die Endfassung mehr Monate
(Lernen ab November 2025).

**Was wir behalten:** nur Fernzüge der Arten {", ".join(report['train_types'])}.
Aus den Halten setzen wir jede Fahrt Halt für Halt wieder zusammen. Eine Fahrt
erkennen wir an ihrer Kennung im Datensatz plus dem Tag, an dem sie
beginnt. Fährt ein Zug über Mitternacht in den nächsten Monat, steht er in
zwei Monatsdateien; wir behalten jeden Halt einmal.
""")
    table = pd.DataFrame({
        "Monat": [month_name(m) for m in data["month"]],
        "Zeilen im Datensatz (alle Züge)": data["rows_all"].map(
            lambda v: de(v, 0)),
        "Fernverkehrs-Halte": data["stops"].map(lambda v: de(v, 0)),
        "Fahrten": data["trips"].map(lambda v: de(v, 0)),
        "Zugnummern": data["trains"].map(lambda v: de(v, 0)),
        "Fahrten lückenlos": data["complete_share"].map(percent),
        "Werte über 300 Min.": data["implausible"].map(lambda v: de(v, 0)),
        "Ankunft fiel aus": data["cancel_share"].map(
            lambda v: percent(v, 1)),
    })
    st.dataframe(table, hide_index=True, width="stretch")
    st.markdown("""
- **„Fahrten lückenlos“**: Bei so vielen Fahrten fehlt kein Halt zwischen dem
  ersten und dem letzten erfassten. Wir zählen dazu je Fahrt die Halte und
  vergleichen mit der Spanne der Haltnummern (Halt 3 bis 9 sollten 7 Halte
  sein).
- **Werte über 300 Minuten** behandeln wir als Datenfehler und lassen den
  einzelnen Wert weg, nicht die ganze Fahrt. Fünf Stunden Verspätung kommen
  vor, sind aber so selten, dass ein Tippfehler in der Quelle wahrscheinlicher
  ist und den Durchschnitt eines ganzen Abschnitts verfälschen würde.
- **Ausgefallene Halte** haben keine Verspätung. Wir lassen sie aus der
  Rechnung heraus, zeigen aber im Verlaufsbild, wie oft ein Halt ausfiel.
  Sonst sähe ein Zug, der oft vorzeitig endet, besser aus, als er ist.
""")
    st.markdown("**Lücken durch fehlgeschlagene Abfragen**: erfasste "
                "Fernverkehrs-Halte je Tag. Rot sind Tage mit weniger als "
                "70 % eines üblichen Tages mit demselben Wochentag.")
    st.plotly_chart(charts.daily_chart(daily), width="stretch",
                    config={"displayModeBar": False})
    gaps = daily[daily["gap"]]
    if gaps.empty:
        st.caption("In den drei Monaten gibt es keinen solchen Tag.")
    else:
        st.caption("Auffällige Tage: " + ", ".join(
            pd.to_datetime(gaps["day"]).dt.strftime("%d.%m.%Y")))


def section_profile(tables, sel):
    """2. The profile: median, spread, gain per section."""
    stops = stops_of(tables["catalog"], sel["train"])
    prof = profile_of(tables["profile"], sel["train"], "alle")
    start = sel["start"]
    name = stops["st"].iloc[start]
    nxt = stops["st"].iloc[start + 1]
    row = prof.loc[name] if name in prof.index else None
    row_next = prof.loc[nxt] if nxt in prof.index else None
    st.header("2. Das Verlaufsbild eines Zuges")
    st.markdown(f"""
Beispiel ist Ihre Auswahl auf der Hauptseite: **{sel['train']}**, Halt
**{name}**.

**Verspätung an einem Halt** ist die tatsächliche minus die planmäßige
Ankunftszeit in Minuten. Am ersten Halt eines Zuges gibt es keine Ankunft,
dort nehmen wir die Abfahrt. Kommt ein Zug zu früh, ist der Wert negativ.
""")
    if row is not None and row["n"] > 0:
        st.markdown(f"""
**Typischer Wert und Spanne.** In {name} haben wir {de(row['n'], 0)} frühere
Fahrten dieses Zuges mit bekannter Verspätung. Wir sortieren sie der Größe
nach:

- Der **Median** ist der mittlere Wert: Die Hälfte der Fahrten war weniger
  verspätet, die Hälfte mehr. Hier **{de(row['p50'], 1)} Minuten**. Wir
  nehmen den Median statt des Durchschnitts, weil einzelne Fahrten mit einer
  Stunde Verspätung den Durchschnitt stark nach oben ziehen würden, obwohl sie
  selten sind.
- Der **10-%-Wert** ({de(row['p10'], 1)} Min.) ist der Wert, unter dem die
  pünktlichsten 10 % der Fahrten liegen, der **90-%-Wert**
  ({de(row['p90'], 1)} Min.) der, über dem die verspätetsten 10 % liegen.
  Dazwischen liegen 8 von 10 Fahrten. Das ist die graue Fläche im Bild.
- **Pünktlich** im Sinne der Bahn (weniger als 6 Minuten) waren hier
  {percent(row['punctual_share'])} der Fahrten.
""")
    if row is not None and row_next is not None and \
            not np.isnan(row_next["run_gain"]):
        st.markdown(f"""
**Zuwachs auf einem Abschnitt.** Für jede Fahrt rechnen wir:
*Verspätung bei Ankunft in {nxt}* minus *Verspätung bei Abfahrt in {name}*.
Kommt ein Zug mit 12 Minuten aus {name} und mit 15 Minuten in {nxt} an, sind
auf dem Abschnitt 3 Minuten dazugekommen. Fährt er Zeit heraus, ist der Wert
negativ. Über {de(row_next['n_run'], 0)} Fahrten gemittelt sind es hier
**{de(row_next['run_gain'], 2)} Minuten**. Das bestimmt die Farbe der Linie.

**Zuwachs beim Halt** ist entsprechend Abfahrt minus Ankunft am selben Halt,
in {name} im Schnitt {de(row['dwell_gain'], 2)} Minuten. Steigen viele Leute
ein oder wird ein Zugteil angehängt, wächst die Verspätung schon im Bahnhof.

Für den Zuwachs nehmen wir den **Durchschnitt**, nicht den Median: Nur
Durchschnitte lassen sich entlang der Strecke aufaddieren, und die Summe der
Zuwächse ergibt dann die Verspätung am Ende.
""")
    st.markdown(f"""
**Wo, nicht warum.** Der Zuwachs zeigt, wo Verspätung sichtbar wird. Wartet
ein Zug vor einem Bahnhof, weil kein Gleis frei ist, zählt das zum Abschnitt
davor, obwohl die Strecke nichts dafür kann. Ob es an der Strecke, am
Fahrplan, an einer Baustelle oder an einem anderen Zug lag, steht nicht in den
Daten.

**Zu wenige Fahrten.** Neben jedem Wert steht, auf wie vielen Fahrten er
beruht. Unter {MIN_TRIPS} Fahrten ist die Linie grau gestrichelt, und es gibt
keine Schätzung. Bei 30 Fahrten sind 10-%- und 90-%-Wert jeweils durch drei
Fahrten bestimmt; weniger halten wir nicht für belastbar.

**Werktag oder Wochenende.** Ein Abschnitt kann montags früh kritisch sein und
sonntags nicht, weil die Auslastung anders ist. Unter „Weitere Angaben“ lässt
sich das Bild deshalb auf Mo–Fr oder Sa/So beschränken. Eine Auswahl nach
Tageszeit gibt es nicht: Eine Zugnummer fährt jeden Tag zur selben Zeit, die
Tageszeit ist also schon durch den Zug festgelegt.

**Wochenverlauf.** Baustellen stehen nicht in den Daten. Im aufklappbaren
Wochenverlauf sieht man je Abschnitt den mittleren Zuwachs aller Fernzüge pro
Kalenderwoche. Mehrere auffällige Wochen am Stück können eine Baustelle sein,
belegen lässt es sich aus den Daten nicht. Weil jeder Monat nur einmal
vorkommt, treffen wir keine Aussagen über Jahreszeiten.
""")


def section_model(report, bundle, sel, tables):
    """3. The estimate: examples, features, models, calibration."""
    est = sel["estimate"]
    stops = stops_of(tables["catalog"], sel["train"])
    months = report["months"]
    pairs = report["pairs"]
    rates = report["rates"]
    feat = est.features.iloc[-1]
    st.header("3. Die Schätzung ab der aktuellen Verspätung")
    st.markdown(f"""
**Woraus das Modell lernt.** Jede frühere Fahrt liefert ein Beispiel für jedes
Paar aus einem Halt und einem späteren Halt (höchstens 20 Halte weiter). Eine
Fahrt mit 6 Halten ergibt so 15 Beispiele, etwa „ab Erfurt mit 12 Minuten,
in München mit wie viel?“. Wir nehmen nur Beispiele, in denen der Zug am
Abfahrtshalt 0 bis 180 Minuten verspätet war: Die Schätzung beginnt, wenn
man die aktuelle Verspätung kennt. Im {month_name(months[0])} sind das
**{de(pairs[months[0]], 0)} Beispiele**, davon lernt das Modell aus einer
Zufallsauswahl von {de(report['train_sample'], 0)} (das reicht und spart
Rechenzeit).

**Was das Modell weiß** (für Ihre Auswahl, letzter Halt):
""")
    rows = [
        ("Zugart", feat["tt"], "ICE, IC, EC oder ECE"),
        ("Zugnummer, übersetzt in eine Zahl", f"{de(feat['rate'], 2)} Min. "
         "pro Stunde Fahrt", "siehe unten"),
        ("Aktueller Halt", feat["origin"], "bekannter Bahnhof"
         if feat["origin_known"] else "seltener Bahnhof, als „Sonstige“"),
        ("Zielhalt", feat["dest"], "bekannter Bahnhof"
         if feat["dest_known"] else "seltener Bahnhof, als „Sonstige“"),
        ("Halte dazwischen", str(int(feat["n_stops"])), ""),
        ("Planmäßige Fahrzeit", f"{int(feat['plan_min'])} Min.", ""),
        ("Aktuelle Verspätung", f"{int(feat['dep_d'])} Min.", ""),
        ("Uhrzeit der Abfahrt (Stunde)", f"{int(feat['hr'])} Uhr", ""),
        ("Wochentag", WEEKDAYS[int(feat["wd"]) - 1], ""),
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Merkmal", "Wert", "Hinweis"]),
                 hide_index=True, width="stretch")
    st.markdown(f"""
**Die Zugnummer als Zahl.** Eine Zugnummer ist ein Name, keine Größe; „ICE
1001“ ist nicht „kleiner“ als „ICE 1003“. Wir übersetzen sie deshalb in das,
was sie über Verspätung verrät: Wie viele Minuten Verspätung sammelt dieser
Zug im {month_name(months[0])} pro Stunde Fahrt? Je Fahrt: Verspätung am
letzten Halt minus Verspätung am ersten, geteilt durch die geplante
Fahrzeit; über alle Fahrten des Zuges zusammengezählt. Damit ein Zug mit
wenigen Fahrten keinen Extremwert bekommt, rechnen wir
{rates['prior_hours']} Stunden „Durchschnittszug“ dazu (im Mittel
{de(rates['overall'], 2)} Min. pro Stunde). Für {sel['train']} ergibt das
**{de(feat['rate'], 2)} Minuten pro Stunde**; bei 8 von 10 Zügen liegt der
Wert zwischen {de(rates['p10'], 2)} und {de(rates['p90'], 2)}. Diese
Übersetzung stammt nur aus dem Lernmonat, damit der Test fair bleibt.

**Bahnhöfe.** Das Verfahren kann höchstens 255 verschiedene Werte pro Merkmal
unterscheiden. Die 240 häufigsten Bahnhöfe behalten ihren Namen, alle anderen
heißen „Sonstige“.

**Fünf Modelle statt einem.** Wir trainieren fünf Modelle mit dem Verfahren
*Gradient Boosting* (scikit-learn, `HistGradientBoostingRegressor`). Gradient
Boosting baut viele kleine Entscheidungsbäume nacheinander, jeder korrigiert
die Fehler der vorherigen. Ein Baum fragt zum Beispiel „Verspätung jetzt über
20 Minuten? Mehr als 4 Halte bis zum Ziel?“ und gibt am Ende eine Zahl aus.

Der Unterschied der fünf Modelle liegt darin, wofür sie bestraft werden. Das
90-%-Modell soll eine Grenze finden, unter der 90 % der Fälle liegen. Liegt
die echte Verspätung darüber, zählt der Fehler neunmal so stark wie
darunter. So lernt das Modell, lieber etwas zu hoch zu schätzen. Beim
50-%-Modell zählen beide Richtungen gleich, es landet beim Median. Die fünf
Modelle (10, 25, 50, 75, 90 %) liefern für dieselbe Eingabe fünf Grenzen.
Kreuzen sich zwei Grenzen, sortieren wir sie.

**Warum nicht einfach nachschlagen?** Man könnte für jeden Zug nachsehen, wie
es früher von Erfurt nach München lief. Bei 12 Minuten Verspätung in Erfurt
gibt es dafür aber kaum frühere Fahrten. Das Modell nutzt auch andere Züge auf
denselben Abschnitten und lernt, wie sich eine Verspätung von 12 Minuten
allgemein weiterentwickelt.
""")
    shifts = report["calibration"]["shifts"]
    test = report["test"]
    st.subheader("Nachjustieren am zweiten Monat")
    st.markdown(f"""
Ein Modell kann systematisch zu eng oder zu weit liegen. Deshalb prüfen wir
im {month_name(months[1])}, den es beim Lernen nicht gesehen hat, jede der
fünf Grenzen einzeln: Liegen wirklich 90 % der echten Werte unter der
90-%-Grenze? Wenn nicht, verschieben wir sie um so viele Minuten, dass es
stimmt. Die Verschiebung ist der 90-%-Wert der Abweichungen „echter Wert
minus Grenze“. Vorher lagen im {month_name(months[1])}
{percent(report['calibration']['coverage_before'], 1)} der Fälle in der
Spanne vom 10-%- bis 90-%-Wert.
""")
    st.dataframe(pd.DataFrame({
        "Grenze": ["10 %", "25 %", "50 %", "75 %", "90 %"],
        "Verschiebung (Min.)": [de(shifts[q], 2) for q in QUANTILE_NAMES],
        "Treffer im Test vorher": [percent(test["hits_raw"][q], 1)
                                   for q in QUANTILE_NAMES],
        "Treffer im Test nachher": [percent(test["hits"][q], 1)
                                    for q in QUANTILE_NAMES],
    }), hide_index=True, width="stretch")
    st.caption("„Treffer“ heißt hier: Anteil der Testfälle, deren echte "
               "Verspätung unter dieser Grenze lag. Ideal wäre jeweils der "
               "Wert in der ersten Spalte.")

    st.subheader("Von fünf Grenzen zu „höchstens 10 Minuten“")
    g = est.goal
    q = g[QUANTILE_NAMES].to_numpy(dtype=float)
    x = 10
    p = prob_at_most(q, x)
    text = (f"Für Ihre Auswahl liegen die fünf Grenzen am Ziel bei "
            f"**{' / '.join(de(v, 1) for v in q)} Minuten**. ")
    if q[0] <= x < q[-1]:
        i = int(np.searchsorted(q, x, side="right")) - 1
        levels = [10, 25, 50, 75, 90]
        text += (f"{x} Minuten liegt zwischen der {levels[i]}-%-Grenze "
                 f"({de(q[i], 1)}) und der {levels[i + 1]}-%-Grenze "
                 f"({de(q[i + 1], 1)}). Auf der Geraden dazwischen ergibt das "
                 f"**{de(100 * p, 0)} %**, angezeigt gerundet auf 5 %.")
    elif x < q[0]:
        text += (f"{x} Minuten liegt unter der 10-%-Grenze, also zeigen wir "
                 "„unter 10 %\“.")
    else:
        text += (f"{x} Minuten liegt über der 90-%-Grenze, also zeigen wir "
                 "„über 90 %\“.")
    st.markdown(text)
    st.markdown(f"""
**Anschluss:** Bei {sel['transfer'] or 'einer'} Minuten Umstiegszeit ist die
Frage „Verspätung am Ziel höchstens so groß wie die Umstiegszeit?“. Wir
nehmen dabei an, dass der Anschlusszug pünktlich fährt, und rechnen keine
Mindest-Umstiegszeit ein. Die Umstiegszeit kommt aus der Buchung der Person,
deshalb brauchen wir keine pauschale Annahme je Bahnhof.

**Ankunftszeit:** planmäßige Ankunft ({clock(est.planned_arrival)} Uhr) plus
die Grenze in Minuten.
""")


def section_test(report):
    """4. How good is it? Honest evaluation on an unseen month."""
    test = report["test"]
    months = report["months"]
    mae = test["mae"]
    st.header("4. Wie gut ist die Schätzung?")
    st.markdown(f"""
**Ehrlich trennen.** Lernen ({month_name(months[0])}), Nachjustieren
({month_name(months[1])}) und Testen ({month_name(months[2])}) passieren auf
verschiedenen, ganzen Monaten. Eine Störung trifft oft viele Züge am selben
Tag; würde man einzelne Fahrten zufällig auf Lernen und Testen verteilen,
kennte das Modell den Störungstag schon und sähe im Test zu gut aus. Mit
ganzen Monaten passiert das nicht. Eine Baustelle, die über das Monatsende
hinaus dauert, kann allerdings in zwei Monaten vorkommen.

**Testumfang:** {de(test['n_pairs'], 0)} Paare aus {de(test['n_trips'], 0)}
Fahrten.

**Vergleichsregeln.** Ein Modell ist nur sinnvoll, wenn es besser ist als
einfache Regeln, die jeder im Kopf rechnen kann:

1. **„Verspätung bleibt gleich“:** 12 Minuten jetzt, 12 Minuten am Ziel.
2. **„plus üblicher Zuwachs“:** aktuelle Verspätung plus das, was zwischen
   diesen beiden Halten im {month_name(months[0])} üblicherweise dazukam
   (Median über alle Fernzüge auf diesem Halte-Paar).
""")
    cols = st.columns(3)
    for col, name in zip(cols, ["Verspätung bleibt gleich",
                                "plus üblicher Zuwachs", "Modell"]):
        col.metric(name, f"{de(mae[name], 2)} Min.",
                   help="Mittlerer absoluter Fehler: um wie viele Minuten "
                        "der wahrscheinliche Wert im Schnitt danebenlag.")
    best_rule = min(mae["Verspätung bleibt gleich"],
                    mae["plus üblicher Zuwachs"])
    st.markdown(f"""
**Mittlerer Fehler** (oben): Für jeden Testfall nehmen wir den Abstand
zwischen geschätzter (Median) und echter Verspätung, ohne Vorzeichen, und
mitteln. Das Modell liegt im Schnitt {de(best_rule - mae['Modell'], 2)}
Minuten näher als die bessere Regel. Je weiter das Ziel, desto größer der
Abstand:
""")
    st.plotly_chart(charts.distance_chart(test["by_distance"]),
                    width="stretch", config={"displayModeBar": False})
    by = pd.DataFrame(test["by_distance"])
    st.dataframe(pd.DataFrame({
        "Halte bis Ziel": by["Halte"],
        "Fälle": by["n"].map(lambda v: de(v, 0)),
        "Spanne im Schnitt (Min.)": by["Breite"].map(lambda v: de(v, 1)),
        "Echter Wert in der Spanne": by["Treffer"].map(percent),
    }), hide_index=True, width="stretch")
    st.markdown(f"""
**Stimmt die Spanne?** Die Spanne vom 10-%- bis zum 90-%-Wert verspricht
„vier von fünf Fällen“. Im Test lag der echte Wert
**{percent(test['coverage'], 1)}** der Fälle darin (vor dem Nachjustieren
{percent(test['coverage_raw'], 1)}). Verlangt haben wir 77 bis 83 %. Die
Spanne ist im Schnitt {de(test['width'], 1)} Minuten breit; je mehr Halte
noch kommen, desto breiter ist sie, und das ist richtig so.

80 % ist eine Konvention: „vier von fünf“ lässt sich gut vermitteln, „drei
von vier“ ginge auch. Entscheidend ist nur, dass die Angabe stimmt.

**Quantilverlust** (der Wert, den die fünf Modelle beim Lernen klein halten,
gemittelt über alle fünf Grenzen): {de(test['pinball_raw'], 3)} vor,
{de(test['pinball'], 3)} nach dem Nachjustieren. Er ist nützlich, um
Modellvarianten zu vergleichen, aber schwer anschaulich zu deuten.

**Stimmen die Wahrscheinlichkeiten?** Zeigt die App „etwa 70 %“, sollte das
in etwa 70 von 100 solchen Fällen auch eintreten. Für jede der vier Grenzen
haben wir die Testfälle nach angezeigter Wahrscheinlichkeit gruppiert und
gezählt, wie oft die Verspätung wirklich darunter blieb. Liegen die Punkte auf
der gestrichelten Linie, stimmt die Angabe.
""")
    gap = np.mean([r["observed"] - r["predicted"]
                   for r in test["reliability"]])
    if abs(gap) < 0.02:
        verdict = "Die angezeigten Wahrscheinlichkeiten stimmen im Mittel."
    elif gap > 0:
        verdict = (f"Die App ist **etwas zu vorsichtig**: Was sie anzeigt, "
                   f"trat im Schnitt {de(100 * gap, 0)} Prozentpunkte "
                   f"häufiger ein. Ein Grund: Der Testmonat "
                   f"{month_name(months[2])} war pünktlicher als der Monat "
                   f"zum Nachjustieren. Das ist der ehrliche Preis dafür, "
                   f"dass wir nicht am Testmonat nachjustieren.")
    else:
        verdict = (f"Die App ist **etwas zu optimistisch**: Was sie anzeigt, "
                   f"trat im Schnitt {de(-100 * gap, 0)} Prozentpunkte "
                   f"seltener ein.")
    st.markdown(verdict)
    st.plotly_chart(charts.reliability_chart(test["reliability"]),
                    width="stretch", config={"displayModeBar": False})
    st.dataframe(pd.DataFrame({
        "Grenze": [f"höchstens {r['x']} Min." for r in test["reliability"]],
        "im Schnitt angezeigt": [percent(r["predicted"])
                                 for r in test["reliability"]],
        "tatsächlich eingetreten": [percent(r["observed"])
                                    for r in test["reliability"]],
    }), hide_index=True, width="stretch")


def section_limits(report):
    """5. Limits and assumptions."""
    st.header("5. Grenzen und Annahmen")
    st.markdown(f"""
- Grundlage sind **frühere Fahrten** derselben Zugnummer. Wir nehmen an, dass
  die Monate {", ".join(month_name(m) for m in report['months'])} die heutige
  Lage abbilden.
- **Baustellen, Sonderfahrpläne und aktuelle Störungen** kennt der
  Demonstrator nicht. An einem Sturmtag weiß er nichts vom Sturm.
- Er **sucht keine Verbindungen**. Den gültigen Fahrplan kennt die Person aus
  ihrer Buchung; wir nutzen die übliche Halteliste des Zuges.
- Die Schätzung **beginnt, wenn die aktuelle Verspätung bekannt ist**. Vor der
  Abfahrt zeigt das Verlaufsbild nur, wie der Zug bisher lief.
- Er zeigt, **wo** Verspätung entsteht, **nicht warum**.
- Eine Zugnummer kann an manchen Tagen anders fahren (andere Halte). Im Bild
  zeigen wir die häufigste Halteliste.
- **Noch offen gegenüber dem Exposé:** Lernzeitraum ab November 2025 statt
  eines Monats; die Intervalle für die Profilwerte (Bootstrap) sind noch nicht
  umgesetzt, weil die passende Blockgröße noch entschieden wird.
""")


def render():
    """Draw the page."""
    tables = load_tables()
    report = tables["report"]
    bundle = load_model()
    sel = current_selection(tables)
    st.title("So rechnen wir")
    st.markdown("""
Diese Seite erklärt jede Zahl der Hauptseite: woher sie kommt, wie wir sie
berechnen und wie gut sie ist. Die Beispiele beziehen sich auf Ihre aktuelle
Auswahl auf der Seite „Meine Fahrt“ und ändern sich mit.

**In einem Satz:** Wir setzen aus öffentlichen Bahn-Daten jede Fernzugfahrt
Halt für Halt zusammen, zeigen für einen Zug, wie sich seine Verspätung
früher entwickelt hat, und schätzen mit fünf Modellen, wie es ab der
aktuellen Verspätung weitergeht, geprüft an einem Monat, den die Modelle nie
gesehen haben.
""")
    st.page_link(st.session_state["trip_page"], label="Zurück zu Meine Fahrt",
                 icon=":material/arrow_back:")
    section_data(report, tables["daily"])
    section_profile(tables, sel)
    section_model(report, bundle, sel, tables)
    section_test(report)
    section_limits(report)
