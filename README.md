# Wann komme ich an?

Demonstrator für das Praktikum FMI-26W08 „Verarbeitung und Visualisierung von
Daten" (ScaDS.AI, Universität Leipzig).

**Eine Funktion:** Sie sitzen in einem verspäteten Fernzug. Sie wählen Zug,
aktuellen Halt, Ziel und die aktuelle Verspätung. Die App zeigt

- **A** wann Sie wahrscheinlich ankommen, mit einer Spanne für vier von fünf
  Fällen,
- **B** wie wahrscheinlich höchstens 5, 10, 15 oder 30 Minuten Verspätung sind
  (und ob Ihr Umstieg klappt),
- **C** wie sich die Verspätung dieses Zuges früher von Halt zu Halt
  entwickelt hat und wo sie typischerweise dazukommt.

Die zweite Seite **„So rechnen wir"** erklärt jede Zahl: Daten, Aufbereitung,
Verlaufsbild, Modelle, Nachjustieren und Test, mit den echten Werten und Ihrer
aktuellen Auswahl als Beispiel.

## Schnellstart mit Docker

```bash
docker compose up --build
```

Dann <http://localhost:8501> öffnen. Beim ersten Start lädt der Dienst
`prepare` drei Monate Bahn-Daten (rund 1,1 GB) nach `data/raw/`, berechnet die
Tabellen und trainiert die Modelle (einige Minuten). Weitere Starts
überspringen das, solange `./data` erhalten bleibt.

## Ohne Docker

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/build_data.py
streamlit run app/streamlit_app.py
```

## Aufbau

| Pfad | Inhalt |
|---|---|
| `src/build_data.py` | Download, Aufbereitung, Verlaufsbild, Modelle, Nachjustieren, Test |
| `app/streamlit_app.py` | Einstieg, zwei Seiten |
| `app/page_trip.py` | Seite „Meine Fahrt" (Eingabe, A, B, C) |
| `app/page_method.py` | Seite „So rechnen wir" |
| `app/core.py` | Laden der Daten und die Schätzung selbst |
| `app/charts.py` | Plotly-Diagramme |
| `data/` | wird erzeugt, nicht im Repository |

## Methode in Kürze

- **Daten:** Fernzüge (ICE, IC, EC, ECE), jede Fahrt Halt für Halt
  zusammengesetzt, Werte über 300 Minuten als Datenfehler entfernt.
- **Monate:** August 2026 zum Lernen, September zum Nachjustieren, Oktober
  zum Testen. Alle drei sind die „früheren Fahrten" im Verlaufsbild.
- **Verlaufsbild:** je Zug und Halt Median sowie 10-%- und 90-%-Wert der
  Verspätung, je Abschnitt der mittlere Zuwachs (Ankunftsverspätung minus
  Abfahrtsverspätung am vorherigen Halt). Unter 30 Fahrten grau, keine
  Schätzung.
- **Schätzung:** fünf Gradient-Boosting-Modelle (scikit-learn
  `HistGradientBoostingRegressor`) mit Quantilverlust für 10/25/50/75/90 %.
  Merkmale: Zugart, Zugnummer (als typische Minuten Verspätung pro Stunde
  Fahrt), aktueller Halt, Zielhalt, Zahl der Halte, planmäßige Fahrzeit,
  aktuelle Verspätung, Stunde, Wochentag.
- **Nachjustieren:** jede der fünf Grenzen wird im September so verschoben,
  dass sie dort genau stimmt.
- **Test:** mittlerer Fehler gegenüber den Regeln „Verspätung bleibt gleich"
  und „plus üblicher Zuwachs", Anteil der echten Werte in der Spanne,
  Verlässlichkeit der Wahrscheinlichkeiten.

## Daten und Lizenz

Halte, Verspätungen, Ausfälle: Deutsche Bahn über
[piebro/deutsche-bahn-data](https://huggingface.co/datasets/piebro/deutsche-bahn-data),
CC BY 4.0. Das vollständige Netz ist erst ab November 2025 erfasst.

## Grenzen

Keine Baustellen, Sonderfahrpläne oder aktuellen Störungen; keine
Verbindungssuche; ein Umstieg wird nur als „Verspätung höchstens so groß wie
die Umstiegszeit" geprüft, bei pünktlichem Anschlusszug. Der Demonstrator
zeigt, wo Verspätung entsteht, nicht warum.
