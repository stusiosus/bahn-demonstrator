"""Method page: every number on the map, explained in plain words."""

import pandas as pd
import streamlit as st

import charts
from core import (BANDS, MIN_TRIPS, REGULAR_SHARE, de, load_tables,
                  month_name, percent, period, ranking, sections_for, signed,
                  undirected)


def section_row(whole, von, nach):
    """One directed section (all days, whole day) or None."""
    rows = whole[(whole["von"] == von) & (whole["nach"] == nach)]
    return None if rows.empty else rows.iloc[0]


def data_part(report, daily):
    """1. Where the data comes from."""
    st.header("1. Woher die Daten kommen")
    data = report["data"]
    st.markdown(f"""
Die Daten stammen aus dem offenen Datensatz **deutsche-bahn-data** von
piebro auf Hugging Face. Er sammelt laufend die Abfahrtstafeln der Deutschen
Bahn: für jeden Halt eines Zuges die geplante und die tatsächliche Ankunft
und Abfahrt. Eine Zeile ist ein Halt.

Wir nehmen **{period(report)}** und davon nur den Fernverkehr:
{", ".join(report["train_types"])}. Von rund
{de(sum(m["rows_all"] for m in data) / 1e6)} Millionen Zeilen bleiben so
{de(sum(m["stops"] for m in data), 0)} Halte in
{de(sum(m["trips"] for m in data), 0)} Fahrten übrig.
""")
    table = pd.DataFrame({
        "Monat": [month_name(m["month"]) for m in data],
        "Halte": [de(m["stops"], 0) for m in data],
        "Fahrten": [de(m["trips"], 0) for m in data],
        "davon lückenlos": [percent(m["complete_share"]) for m in data],
        "Züge (Nummern)": [de(m["trains"], 0) for m in data],
        "Halt fiel aus": [percent(m["cancel_share"], 1) for m in data],
        "unplausibel": [m["implausible"] for m in data],
    })
    st.dataframe(table, hide_index=True, width="stretch")
    lo, hi = report["plausible"]
    st.markdown(f"""
- **Lückenlos** heißt: Für die Fahrt fehlt kein Halt zwischen dem ersten und
  dem letzten. Fehlt einer, rechnen wir trotzdem mit den übrigen Halten.
- **Halt fiel aus**: Ein ausgefallener Halt hat keine echte Verspätung. Er
  fließt in keinen Durchschnitt ein.
- **Unplausibel**: Verspätungen unter {signed(lo, 0)} oder über {hi} Minuten halten
  wir für Erfassungsfehler und lassen sie weg. Das betrifft nur eine
  Handvoll Werte.

Damit Lücken in der Erfassung nicht unbemerkt bleiben, zählen wir die Halte
pro Tag. Ein Tag mit weniger als 70 % eines normalen Tages derselben
Wochentage würde rot erscheinen. In diesem Zeitraum gibt es
{"keinen solchen Tag" if not daily["gap"].any() else
 "einen solchen Tag" if daily["gap"].sum() == 1 else
 f"{int(daily['gap'].sum())} solcher Tage"}.
""")
    st.plotly_chart(charts.daily_chart(daily), width="stretch",
                    config={"displayModeBar": False})


def section_part(report, whole):
    """2. What a section is and how the gain is calculated."""
    st.header("2. Abschnitt und Zuwachs")
    counts = report["sections"]
    lo, hi = report["run_range"]
    st.markdown(f"""
Ein **Abschnitt** ist die Strecke zwischen zwei Halten, die ein Zug direkt
nacheinander anfährt, zum Beispiel Frankfurt Hbf → Mannheim Hbf. Fährt ein
Zug ohne Halt von Berlin-Spandau nach Hannover, ist auch das ein Abschnitt.
Insgesamt gibt es **{de(counts["directed"], 0)} Abschnitte** (jede
Fahrtrichtung zählt einzeln).

Aus den Fahrten entstehen {de(counts["pairs_all"], 0)} solcher Paare aus
zwei aufeinanderfolgenden Halten. Davon nutzen wir
**{de(counts["pairs_used"], 0)}**. Der Rest fällt weg, weil ein Halt
ausfiel, eine Zeit fehlt, ein Wert unplausibel war oder die geplante
Fahrzeit nicht zwischen {lo} und {hi} Minuten lag. {counts["same_name"]} Paare
hatten zweimal denselben Bahnhofsnamen hintereinander – das ist kein
Abschnitt, sondern ein Fehler im Datensatz.
""")
    ex = report["example_trip"]
    von, nach = report["example_section"]
    row = section_row(whole, von, nach)
    st.subheader("Der Zuwachs an einem echten Beispiel")
    st.markdown(f"""
Der **Zuwachs** ist die Verspätung bei Ankunft am nächsten Halt minus die
Verspätung bei Abfahrt am Halt davor. Er misst, wie viel Verspätung **auf
diesem Abschnitt dazukommt** – egal, wie viel der Zug schon mitbringt.

Ein echter Fall: **{ex["train"]} am {pd.Timestamp(ex["day"]):%d.%m.%Y}**.

| | Verspätung |
|---|---|
| Abfahrt {von} (planmäßig {ex["dep_time"]} Uhr) | {ex["dep_von"]} Min. |
| Ankunft {nach} ({ex["plan_min"]} Min. später geplant) | {ex["arr_nach"]} Min. |
| **Zuwachs auf dem Abschnitt** | **{signed(ex["gain"], 0)} Min.** |

Der Zug war in Mannheim zwar {ex["arr_nach"]} Minuten zu spät, aber nur
{ex["gain"]} davon sind zwischen Frankfurt und Mannheim entstanden. Den Rest
hat er mitgebracht.

Das machen wir für jede Fahrt und bilden den Durchschnitt. Auf
{von} → {nach} sind das **{de(row["n"], 0)} Fahrten** und im Schnitt
**{signed(row["gain"])} Minuten** Zuwachs.
""")


def why_part(whole):
    """3. Why gain and not the delay itself."""
    st.header("3. Warum Zuwachs und nicht einfach die Verspätung?")
    pairs = [("Frankfurt (Main) Hbf", "Mannheim Hbf"),
             ("Mannheim Hbf", "Frankfurt (Main) Hbf")]
    top = ranking(whole, "gain").iloc[0]
    pairs.append((top["von"], top["nach"]))
    regular = whole[whole["regular"] & (whole["n"] >= 300)]
    blue = regular.sort_values("gain").iloc[0]
    pairs.append((blue["von"], blue["nach"]))
    rows = pd.DataFrame([section_row(whole, a, b) for a, b in pairs])
    rows["name"] = rows["von"] + " →<br>" + rows["nach"]
    fm = rows.iloc[0]
    st.markdown(f"""
Die naheliegende Zahl wäre die durchschnittliche Verspätung bei Ankunft.
Sie sagt aber vor allem, **was ein Zug mitbringt**. Zwischen Frankfurt und
Mannheim sieht man das deutlich: Die Züge kommen in Mannheim im Schnitt mit
**{de(fm["arr_nach"])} Minuten** an, auf dem Abschnitt selbst kommen aber
nur **{signed(fm["gain"])} Minuten** dazu. Wer nur die Ankunftsverspätung
zeigt, würde Mannheim–Frankfurt zum Engpass erklären, obwohl die
Verspätung woanders entstanden ist.
""")
    st.plotly_chart(charts.compare_chart(rows), width="stretch",
                    config={"displayModeBar": False})
    st.markdown(f"""
Grau ist die Ankunftsverspätung, farbig der Zuwachs. Auf
**{top["von"]} → {top["nach"]}** entsteht tatsächlich viel
({signed(top["gain"])} Minuten), auf **{blue["von"]} → {blue["nach"]}** wird
im Schnitt sogar aufgeholt ({signed(blue["gain"])} Minuten) – meist, weil
der Fahrplan dort etwas Reserve enthält.
""")


def per_hour_part(whole):
    """4. Per hour of travel."""
    st.header("4. Je Abschnitt oder je Stunde Fahrt?")
    regular = whole[whole["regular"] & (whole["n"] >= 300)]
    long = regular.sort_values("plan_min", ascending=False).iloc[0]
    short = regular[regular["plan_min"] <= 20].sort_values(
        "per_hour", ascending=False).iloc[0]
    st.markdown(f"""
Ein langer Abschnitt ohne Halt hat mehr Zeit, Verspätung zu sammeln, als
ein kurzer. Deshalb lässt sich die Farbe umschalten auf **Minuten je Stunde
Fahrt**: Zuwachs geteilt durch die geplante Fahrzeit in Stunden.

- **{long["von"]} → {long["nach"]}**: {signed(long["gain"])} Minuten Zuwachs
  bei {de(long["plan_min"], 0)} Minuten Fahrzeit, also
  {signed(long["per_hour"])} Minuten je Stunde.
- **{short["von"]} → {short["nach"]}**: {signed(short["gain"])} Minuten bei
  nur {de(short["plan_min"], 0)} Minuten Fahrzeit, also
  {signed(short["per_hour"])} Minuten je Stunde.

Je Abschnitt beantwortet „Wo verliere ich als Fahrgast die meiste Zeit?“,
je Stunde „Wo ist das Netz am stärksten gestört?“. Beides ist richtig, nur
eine andere Frage.
""")


def dwell_part(tables):
    """5. Delay while standing."""
    st.header("5. Verspätung beim Halten")
    stations = tables["stations"]
    big = stations[stations["n_dwell"] >= 3000].sort_values(
        "dwell_gain", ascending=False)
    worst, best = big.iloc[0], big.iloc[-1]
    st.markdown(f"""
Verspätung entsteht nicht nur unterwegs, sondern auch beim Halten: wenn
das Ein- und Aussteigen länger dauert als geplant oder ein Zug auf einen
Anschluss wartet. Das messen wir als Verspätung bei Abfahrt minus
Verspätung bei Ankunft am selben Bahnhof.

Unter den großen Bahnhöfen (mindestens 3.000 Halte) kommt in
**{worst["st"]}** am meisten dazu ({signed(worst["dwell_gain"])} Minuten im
Schnitt), in **{best["st"]}** am wenigsten
({signed(best["dwell_gain"])} Minuten). Auf der Karte steht der Wert, wenn
man mit der Maus auf einen Bahnhofspunkt zeigt. In der Ansicht „Halt für
Halt“ einer Verbindung ist er ein eigener Balken.
""")


def map_part(tables, report):
    """6. How the map is drawn."""
    st.header("6. Wie die Karte entsteht")
    whole = sections_for(tables["sections"], "alle", "alle")
    net = undirected(whole[whole["regular"]], tables["stations"])
    pair = net[(net["a"] == "Frankfurt (Main) Hbf")
               & (net["b"] == "Mannheim Hbf")]
    days = report["n_days"]
    need = int(REGULAR_SHARE * days)
    n_regular = int(whole["regular"].sum())
    temp = whole[~whole["regular"] & (whole["n"] >= MIN_TRIPS)]
    detour = temp.sort_values("gain", ascending=False).iloc[0]
    text = f"""
- **Linien**: Jede Linie verbindet zwei Bahnhöfe auf gerader Strecke. Den
  echten Gleisverlauf kennen die Daten nicht. Die Koordinaten der Bahnhöfe
  stammen aus der offenen Bahnhofsliste der DB (db-stations); alle
  {report["stations"]["all"]} Bahnhöfe ließen sich zuordnen.
- **Beide Richtungen**: Auf der Karte liegen Hin- und Rückrichtung
  übereinander. Wir zeigen deshalb den gemeinsamen Durchschnitt,
  gewichtet nach der Zahl der Fahrten. Fährt man mit der Maus auf die Linie,
  stehen beide Richtungen einzeln da."""
    if not pair.empty:
        p = pair.iloc[0]
        text += f""" Frankfurt–Mannheim: zusammen {signed(p["gain"])} Minuten
  bei {de(p["n"], 0)} Fahrten."""
    text += f"""
- **Dicke**: Die meistbefahrene Hälfte der Abschnitte ist dicker gezeichnet.
  Abschnitte mit mehr als {charts.LONG_SECTION} Minuten Fahrt ohne Halt
  (etwa Sprinter-Züge) sind dünn, weil sie quer über andere Linien laufen
  und sonst die Halte dazwischen verdecken würden. Sie haben fast immer viel
  Zuwachs, schon weil die Fahrt so lang ist.
- **Grau**: Unter {MIN_TRIPS} Fahrten ist ein Durchschnitt zu zufällig. Bei
  so wenigen Fahrten kann eine einzige stark verspätete Fahrt den Wert um
  mehrere Minuten verschieben.
- **Zeitweise befahrene Abschnitte**: {n_regular} Abschnitte wurden an
  mindestens der Hälfte der {days} Tage befahren (also an mindestens {need}
  Tagen). Die übrigen sind oft Umleitungen während einer Baustelle und
  standardmäßig ausgeblendet. Beispiel: **{detour["von"]} →
  {detour["nach"]}** wurde nur an {detour["n_days"]} Tagen befahren, mit
  {signed(detour["gain"])} Minuten Zuwachs im Schnitt. Würden wir solche
  Abschnitte mitzählen, stünden Umleitungen oben in der Rangliste statt der
  dauerhaften Engpässe.
"""
    st.markdown(text)


SPOKEN = {"morgens": "morgens", "tagsueber": "tagsüber",
          "abends": "zum Feierabend", "nachts": "abends/nachts"}


def when_part(tables):
    """7. When."""
    st.header("7. Wann: Uhrzeit, Wochentag, Monat")
    labels = ", ".join(f"{v.split(' (')[0]} {v.split(' (')[1][:-1]}"
                       for k, v in BANDS.items() if k != "alle")
    sec = tables["sections"]
    rows = sec[(sec["von"] == "Frankfurt (Main) Hbf")
               & (sec["nach"] == "Mannheim Hbf") & (sec["grp"] == "alle")
               & (sec["band"] != "alle")].set_index("band")
    example = ""
    if len(rows) == 4:
        example = (" Frankfurt → Mannheim zum Beispiel: " + ", ".join(
            f"{SPOKEN[b]} {signed(rows.loc[b, 'gain'])}"
            for b in ("morgens", "tagsueber", "abends", "nachts"))
            + " Minuten.")
    st.markdown(f"""
Jede Fahrt auf einem Abschnitt bekommt die **Uhrzeit**, zu der sie am
ersten der beiden Halte planmäßig abfährt, und den **Wochentag**, an dem
die ganze Fahrt begann. Daraus bilden wir Gruppen: {labels}; dazu
Montag–Freitag und Samstag/Sonntag. Für jede Gruppe rechnen wir den Zuwachs
genauso wie oben, nur über weniger Fahrten.{example}

Der **Zeitraum** ist auf den Tag genau frei wählbar. Eine Fahrt gehört zu
dem Tag, an dem sie begonnen hat. Für jeden Zeitraum rechnen wir alle Werte
aus den einzelnen Fahrten neu, mit denselben Formeln wie für das ganze Jahr.
Je kürzer der Zeitraum, desto weniger Fahrten: Unter 30 zeigen wir einen
Abschnitt grau. „Regelmäßig befahren“ heißt, dass an mindestens der Hälfte
der Tage des gewählten Zeitraums Züge fuhren.

Das **Histogramm** zeigt, was ein Durchschnitt verdeckt: bei wie vielen
Fahrten wie viele Minuten dazukamen. Kommt bei fast jeder Fahrt etwas dazu,
liegt der Berg der Balken rechts von null. Sind es wenige sehr schlechte
Fahrten, liegt der Berg bei null, und rechts steht ein langer Ausläufer.
Dann ist der Durchschnitt deutlich höher als der Median, also der Wert der
mittleren Fahrt. Die Balken ganz außen sammeln alle noch extremeren Fahrten.

Der **Monatsverlauf** zeigt den Zuwachs je Monat, über ein ganzes Jahr. Er
macht sichtbar, ob ein Abschnitt dauerhaft schwierig ist oder nur einige
Monate lang – etwa während einer Baustelle – und ob es im Winter oder im
Sommer schlechter läuft. Wer genauer hinsehen will, findet darunter den
Verlauf Woche für Woche. In der Ansicht **„Monat für Monat“** läuft die
ganze Karte als Film durch die Monate des Zeitraums; ist eine Verbindung gewählt,
nur die Strecke dieser Verbindung, mit allen Fernzügen auf ihren
Abschnitten.

**🚧 Hier könnte eine Baustelle sein.** Für jeden Abschnitt, der das ganze
Jahr befahren wird, bestimmen wir einen *üblichen Monat*: den mittleren
Wert (Median) der zwölf Monate. Ein einzelner schlechter Monat zieht ihn
deshalb kaum nach oben. Ein Monat bekommt das Zeichen – auf der Karte zusätzlich einen
gelb-schwarzen Rand um den Abschnitt –, wenn

- mindestens **5 Minuten mehr** dazukamen als im üblichen Monat (bei
  mindestens 30 Fahrten), oder
- auf einem sonst viel befahrenen Abschnitt (ab 300 Fahrten im Monat)
  **nicht einmal ein Viertel** der üblichen Züge fuhr – dann war die Strecke
  vermutlich gesperrt und die Züge wurden umgeleitet.

Beispiel: Köln Hbf → Aachen Hbf, sonst +3,0 Minuten, im Juli 2026
+16,2 Minuten bei 240 Fahrten. Ob dort wirklich gebaut wurde, steht nicht
in den Daten. Das Zeichen sagt nur: Hier lohnt es sich, nachzusehen. Die Ursache selbst steht nicht in den Daten;
wir sagen deshalb immer „wo“ und „wann“, nie „warum“.
""")


def connection_part(report):
    """8. Connections."""
    st.header("8. Eine Verbindung von A nach B")
    st.markdown(f"""
Für jede Zugnummer bestimmen wir ihre **übliche Haltefolge**: die
Reihenfolge der Halte, die bei den meisten Fahrten vorkam, mit den
Planzeiten einer dieser Fahrten. Das ergibt {de(report["n_trains"], 0)}
Züge, die mindestens fünfmal gefahren sind. Einen Reiseplaner mit Umstiegen
bauen wir bewusst nicht: Dafür fehlen in den Daten die Regionalzüge, und
die Ergebnisse würden vom DB Navigator abweichen.

Wählt man „Von“ und „Nach“, suchen wir alle Züge, die erst in A und später
in B halten und im gewählten Zeitfenster in A abfahren. Welche Nummer ein
Zug trägt, ist dabei egal: Züge, die **denselben Weg** fahren, fassen wir
zusammen. Derselbe Weg heißt, jeder Halt des einen Zuges liegt höchstens
10 km neben der Strecke des anderen und umgekehrt. Ob ein ICE in Siegburg
hält oder nicht, ändert den Weg also nicht; ob er über Würzburg oder über
Stuttgart fährt, schon. Von Düsseldorf nach München werden so aus 32 Zügen
vier Wege.

Für jeden Weg zeigen wir:

- **Ø ab**: durchschnittliche Verspätung bei Abfahrt in A,
- **Ø an**: durchschnittliche Verspätung bei Ankunft in B,
- **dazu**: die Differenz, also was unterwegs dazukommt.

Jeder Zug zählt mit seinen Fahrten, ein Zug mit 100 Fahrten also mehr als
einer mit 20. Die Ansicht **Halt für Halt** zerlegt die Differenz in
Abschnitte und Halte. Gezeigt werden die Halte, an denen Züge mit
mindestens drei Vierteln der Fahrten halten; seltenere Halte stecken im
Abschnitt drumherum. Die Balken addieren sich fast genau zur gemessenen
Ankunftsverspätung, die Abweichung liegt meist unter einer Minute.
""")


def limits_part(report):
    """9. Limits."""
    st.header("9. Was der Demonstrator nicht kann")
    st.markdown(f"""
- **Keine Ursachen.** Wartet ein Zug vor einem Bahnhof auf ein freies Gleis,
  zählt das zum Abschnitt davor. Wir sehen, wo Verspätung sichtbar wird,
  nicht, wer oder was sie verursacht hat.
- **Keine Vorhersage.** Alle Zahlen beschreiben vergangene Fahrten
  ({period(report)}). Ob es morgen genauso ist, sagen sie nicht.
- **Nur Fernverkehr.** Regionalzüge und S-Bahnen auf denselben Gleisen sind
  nicht dabei, obwohl sie die Engpässe mitverursachen.
- **Durchschnitte.** Ein Durchschnitt reagiert auf einzelne sehr große
  Verspätungen. Deshalb zeigen wir zusätzlich, in wie viel Prozent der
  Fahrten 5 Minuten oder mehr dazukamen.
- **Vier Monate.** Jahreszeiten (Winter, Ferien) sind damit nur teilweise
  abgedeckt.
""")


def render():
    """Draw the page."""
    tables = load_tables()
    report = tables["report"]
    whole = sections_for(tables["sections"], "alle", "alle")
    st.title("So rechnen wir")
    st.markdown("Diese Seite erklärt jede Zahl auf der Karte – mit echten "
                "Werten aus den Daten. Alle Beispiele werden beim Start neu "
                "aus denselben Dateien berechnet, die auch die Karte "
                "nutzt.")
    data_part(report, tables["daily"])
    section_part(report, whole)
    why_part(whole)
    per_hour_part(whole)
    dwell_part(tables)
    map_part(tables, report)
    when_part(tables)
    connection_part(report)
    limits_part(report)
