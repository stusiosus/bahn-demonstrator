# Wann komme ich wirklich an? (Prototyp)

Demonstrator für das Praktikum FMI-26W08 „Verarbeitung und Visualisierung von
Daten" (ScaDS.AI, Universität Leipzig). Er sagt für Fernverkehrsfahrten der
Deutschen Bahn nicht nur eine Ankunftszeit voraus, sondern eine **Spanne** und
die Wahrscheinlichkeit, einen Umstieg zu schaffen, und zeigt, **wo im Netz
Verspätung entsteht**.

> Stand: erster Prototyp zum Ausprobieren von Visualisierung und Performance.

## Schnellstart mit Docker

Voraussetzung: [Docker Desktop](https://www.docker.com/products/docker-desktop/)
oder Docker mit Compose-Plugin.

```bash
docker compose up --build
```

Dann im Browser <http://localhost:8501> öffnen.

Beim **ersten Start** lädt der Dienst `prepare` rund 730 MB Bahn-Daten
(September und Oktober 2026) nach `data/raw/`, rechnet Kennzahlen aus und
trainiert die Modelle. Das dauert je nach Rechner und Internet etwa 5 bis 10
Minuten. Erst danach startet die App. Bei weiteren Starts ist alles schon da
und die App ist nach wenigen Sekunden erreichbar.

Beenden mit `Strg+C` oder `docker compose down`.

## Was die App zeigt

1. **Meine Fahrt**: Von, Nach, optional ein Umstiegsbahnhof, Datum und Uhrzeit.
   Die App sucht passende ICE/IC-Verbindungen (direkt oder mit einem
   Umstieg) und zeigt die wahrscheinliche Ankunft, eine 80-%-Spanne, die
   Wahrscheinlichkeit für einen klappenden Umstieg und die Verteilung der
   Verspätung, fein aufgeschlüsselt. Die Fahrt läuft animiert über die
   Karte. Optional kann man die aktuelle Verspätung angeben.
2. **Wo entsteht Verspätung?**: Netzkarte aller Abschnitte. Farbe und Dicke
   zeigen, wie viele Minuten Züge dort im Schnitt dazubekommen, Punkte den
   Verlust beim Halten. Filterbar nach Tageszeit.
3. **Wie gut ist das Modell?**: Fehler auf einem Testmonat, den das Modell nie
   gesehen hat, im Vergleich mit zwei einfachen Faustregeln.

## Ohne Docker (Entwicklung)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/build_prototype.py          # lädt Daten, trainiert Modelle
streamlit run app/streamlit_app.py
```

## Aufbau

| Pfad | Inhalt |
|---|---|
| `src/prepare_data.py` | Download, Bahnhofskoordinaten, Tageskarte (erster Kartenentwurf) |
| `src/build_map.py` | statische, animierte HTML-Karte eines Tages |
| `src/build_prototype.py` | Vorberechnung für die App: Kennzahlen, Zugkatalog, Modelle, Testergebnisse |
| `app/streamlit_app.py` | Oberfläche (nur Streamlit-Code) |
| `app/connections.py` | Verbindungssuche: direkt oder mit einem Umstieg |
| `app/forecast.py` | Prognose und Monte-Carlo-Simulation für Umstiege |
| `app/charts.py` | Plotly-Diagramme und Karten |
| `data/` | wird erzeugt, nicht im Repository |

## Methode in Kürze

- **Modell:** Gradient Boosting (scikit-learn `HistGradientBoostingRegressor`)
  mit Quantilverlust für die 10/25/50/75/90-%-Quantile der Ankunftsverspätung.
  Merkmale: Zugart, Start- und Zielhalt, Zahl der Halte, geplante Fahrzeit,
  Stunde, Wochentag und optional die aktuelle Verspätung. Gelernt auf
  September 2026, getestet auf Oktober 2026.
- **Umstiege:** 2.000 simulierte Fahrten. Ankunft des ersten Zuges und Abfahrt
  des zweiten werden aus den vorhergesagten Verteilungen gezogen. Klappt der
  Umstieg nicht (mindestens 6 Minuten), geht es mit dem nächsten Zug weiter.
- **Engpässe:** Verspätungszuwachs je Abschnitt (Strecke) und je Halt
  (Bahnhof), gemittelt über alle Fahrten des Testmonats.

## Daten und Lizenzen

- Halte, Verspätungen, Ausfälle: Deutsche Bahn über
  [piebro/deutsche-bahn-data](https://huggingface.co/datasets/piebro/deutsche-bahn-data),
  CC BY 4.0. Vollständiges Netz erst ab November 2025, davor nur 131 große Bahnhöfe.
- Bahnhofskoordinaten: [db-stations](https://github.com/derhuerst/db-stations) 5.0.2
  (Stand Dezember 2022), berechnet aus DB Open Data (StaDa).
- Kartenhintergrund: © OpenStreetMap-Mitwirkende, © CARTO.

## Bekannte Grenzen

- Nur ICE und IC, höchstens ein Umstieg, keine Nahverkehrszüge.
- Der Fahrplan stammt aus dem Oktober 2026; jeder Zug gilt als täglich
  verkehrend. Für einen echten Tagesfahrplan fehlt noch die Anbindung.
- Gelernt wird bisher nur auf einem Monat, ohne Wetter und ohne aktuelle Lage
  im Netz. Die 80-%-Spanne trifft im Test nur rund 76 % der Fälle und muss
  noch kalibriert werden.
- Verspätungen über 300 Minuten gelten als Datenfehler; ausgefallene Halte
  sind nicht enthalten.
