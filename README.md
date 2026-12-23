# Wo entsteht Verspätung im Fernverkehr?

Demonstrator für das Praktikum FMI-26W08 „Verarbeitung und Visualisierung von
Daten" (ScaDS.AI, Universität Leipzig).

**Eine Funktion:** Eine Deutschlandkarte des Fernverkehrsnetzes. Jeder
Abschnitt zwischen zwei Halten ist danach eingefärbt, wie viel Verspätung
**dort dazukommt** (nicht, wie viel ein Zug schon mitbringt). Filter nach
Wochentag und Uhrzeit zeigen, **wann** es eng wird. Wählt man „Von“ und
„Nach“, erscheinen alle Züge ohne Umstieg auf dieser Verbindung; einer wird
auf der Karte hervorgehoben und Halt für Halt aufgeschlüsselt.

Es gibt keine Vorhersage: Alle Zahlen sind Durchschnitte über vergangene
Fahrten. Die zweite Seite **„So rechnen wir“** erklärt jede Zahl mit echten
Werten aus den Daten.

## Schnellstart mit Docker

```bash
docker compose up --build
```

Dann <http://localhost:8501> öffnen. Beim ersten Start lädt der Dienst
`prepare` ein Jahr Bahn-Daten (Dezember 2025 bis November 2026). Jeder
Monat wird geladen (rund 360 MB), sofort auf die Fernzüge und die
benötigten Spalten gekürzt (rund 6 MB, in `data/fern/`) und die große Datei
wieder gelöscht. Danach werden die Tabellen berechnet. Das dauert je nach
Leitung 5 bis 15 Minuten. Weitere Starts überspringen das,
solange `./data` erhalten bleibt.

## Ohne Docker

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/build_data.py
streamlit run app/streamlit_app.py
```

## Aufbau

- `src/build_data.py` lädt die Monatsdateien, bereinigt die Halte und
  schreibt kleine Tabellen nach `data/processed/app/`: Abschnitte (Zuwachs je
  Abschnitt, Wochentag und Uhrzeit), Wochenverlauf, Bahnhöfe mit Koordinaten,
  Haltefolgen der Züge und ein Bericht mit Zählungen.
  Dazu kommen zwei Dateien mit den einzelnen Fahrten (zusammen 18 MB). Aus
  ihnen rechnet die App jeden frei gewählten Zeitraum und das Histogramm,
  mit denselben Funktionen wie für das ganze Jahr.
- `app/page_network.py` ist die Karte mit Verbindungsauswahl,
  `app/page_method.py` die Erklärseite, `app/charts.py` alle Grafiken,
  `app/core.py` Laden und kleine Berechnungen.

## Exposé

Der aktuelle Stand liegt unter [`expose/expose.pdf`](expose/expose.pdf), die
LaTeX-Quelle dazu in [`expose/expose.tex`](expose/expose.tex) (eine Datei,
Literatur enthalten; braucht nur das Logo in `expose/Bilder/`).

## Daten

- Verspätungen: [piebro/deutsche-bahn-data](https://huggingface.co/datasets/piebro/deutsche-bahn-data)
  (CC BY 4.0), Dezember 2025 bis November 2026, nur ICE, IC, EC und ECE.
  Dezember 2026 fehlt, weil der Monat noch läuft.
- Bahnhofskoordinaten: [db-stations](https://github.com/derhuerst/db-stations),
  berechnet aus DB Open Data.
- Ländergrenzen und Küsten: Natural Earth (über Plotly).
