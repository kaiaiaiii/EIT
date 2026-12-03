# EIT – wiederhergestellter Arbeitsstand

**Ausgangspunkt:** `aktuelle codes_final_23.02.2023.zip.zip`, insbesondere `Measurement4_automated.py`. Stand der Aufbereitung: 29.09.2026.

**Geprüft:** Offline-Auswertung, echte Netzgewichte, deterministische Rekonstruktion, Messablauf mit simulierten Geräten und ausgewählte Fehlerfälle. **Nicht geprüft:** reale Messhardware, Bildqualität gegenüber bekannten Phantomen, tatsächliche Roboterbewegungen und Pumpenregelung. Die ursprüngliche Softwareumgebung ist im Archiv nicht dokumentiert; dieses Paket definiert eine neue, getestete Python-Umgebung.

## Einstieg

Im entpackten Ordner `EIT_clean` mit **Python 3.12**:

```bash
python -m venv .venv
```

Windows PowerShell: `.venv\Scripts\Activate.ps1`  
Linux: `source .venv/bin/activate`

```bash
python -m pip install -r requirements.txt
python -m eit doctor
python -m eit demo --output demo_output
```

Die Demo benötigt keine Geräte. Sie erzeugt synthetische Spannungssignale, wertet CSV-Dateien aus und führt das wiederhergestellte ConvNet mit den echten Gewichten aus. Ihr Bild ist ausschließlich ein Softwaretest, keine simulierte physikalische EIT-Rekonstruktion. Für einen weiteren Lauf einen neuen Ausgabeordner verwenden.

`requirements.txt` enthält exakt die hier geprüften Bibliotheksversionen. Das verwendete OpenCV-Paket ist `opencv-python-headless`; die aktiven Werkzeuge benötigen keine OpenCV-Fenster. Nicht gleichzeitig zusätzlich `opencv-python` installieren. PyTorch läuft auf der CPU; dessen Standardpaket kann zusätzliche GPU-Bibliotheken installieren. Es werden keine Trainingsdaten und kein CUDA-Gerät benötigt.

## Vorhandene Daten auswerten

```bash
python -m eit evaluate Messung/EIT_0000.csv Messung/EIT_0001.csv --frequency 5000
python -m eit reconstruct --reference Messung/Evaluation/EIT_000_AP.npy --measurement Messung/Evaluation/EIT_001_AP.npy --output Messung/Evaluation/Recon_0001
```

CSV-Format: Zeit in Sekunden, anschließend genau 16 Analogkanäle in Volt; gleichmäßige Abtastung, eine Zeile pro Sample. Bis zu zehn nichtnumerische Kopfzeilen werden erkannt. Bei abweichender Kanalreihenfolge `eit.evaluation.evaluate(..., channel_order=[...])` aufrufen; die Messkonfiguration besitzt denselben Parameter.

Das Netz erwartet `(16,16,2)` mit `[GND-Elektrode, Spannungselektrode, Amplitude/Phase]`. Ein Referenzdatensatz ohne Phantom ist zwingend erforderlich. Die beiden mitgelieferten alten AP-Dateien unter `examples/` haben dieses Format, ihre genaue Versuchssituation und ihre Eignung als Referenz sind aber unbekannt.

Rekonstruktionen werden als NPY, CSV, PNG und JSON gespeichert. Die Werte sind **Netzausgaben ohne belegte absolute Leitfähigkeitsskala**. Der Standard verwendet den üblichen PyTorch-Evaluationsmodus. Für den Vergleich mit dem Verhalten des historischen Wrappers:

```bash
python -m eit reconstruct --reference ref.npy --measurement mess.npy --output Vergleich_legacy --batchnorm legacy_batch
```

Diese Modi können deutlich verschiedene Bilder erzeugen. Vor wissenschaftlicher Auswertung mit bekannten Phantomen vergleichen; siehe `docs/REKONSTRUKTION.md`.

## Ersatzrechner für Messungen einrichten

1. **Saleae Logic 1.x** installieren und starten. Unter Options → Preferences → Developer den Scripting Socket Server aktivieren. Der aktive Treiber benutzt `saleae==0.12.0`, Port 10429, und funktioniert nicht über die Logic-2-Automationsschnittstelle. Die Herstellersoftware und USB-Treiber sind nicht Bestandteil dieses Pakets. Siehe [Saleae-Dokumentation](https://www.saleae.com/support/extensions-api/automation-api/automation-legacy-logic1).
2. `config.example.json` nach `config.json` kopieren. `ports.generator` und `ports.mux` explizit eintragen, z. B. `COM4`/`COM5` oder `/dev/ttyUSB0`/`/dev/ttyUSB1`. `python -m serial.tools.list_ports -v` listet die Ports auf.
3. Elektrodenzuordnung am Aufbau prüfen. Übernommen sind **CUR=0, GND=3**, MUX-Pins `0,2,…,30` und Saleae-Kanäle `0,…,15`. Die 16 logischen Elektrodenindizes dürfen nicht mit den 32 Anschlussnummern der Verdrahtungstabelle verwechselt werden. `docs/Anschluss_Elektroden.ods` und die Messnotizen erklären die historische Vertauschung und GND-Änderung.
4. Zunächst manuell platzierte Phantome messen. Kamera, Roboter und Füllstandsregelung sind standardmäßig ausgeschaltet. Referenz ist immer die erste Aufnahme; die Schale muss dabei leer sein.

```bash
python -m eit measure --config config.json --output Messung_neu --count 2
```

`--count 2` bedeutet eine Referenz und eine Objektmessung. Der Ausgabeordner muss neu sein. Die Konfiguration und der Fortschritt werden in `session.json` festgehalten. Die Aufnahme ist gegenüber dem Original von 3,5 auf 5 s verlängert, um die serielle Schaltzeit abzudecken. Zu lange Schaltzyklen werden nach dem Speichern der Rohdaten als Fehler gemeldet.

Generator: 5 kHz, Amplitudenparameter 5 V wie im letzten Skript. Der Kommentar des Originals nennt eine externe Stromquelle mit 1 mA/V; das Paket bestätigt weder deren Kalibrierung noch die Last-/Amplitudeneinstellung des Generators.

## Optionale Geräte

- **Kamera:** `camera.enabled=true`; Index, tatsächliche Auflösung und Kalibrierordner einstellen. Historische Kalibrierdateien vom 02.02.2023 liegen bei. Die damals angeforderte Auflösung war 3840×2160; die tatsächlich kalibrierte Auflösung ist in den CSV-Dateien nicht gespeichert. Eine andere Kamera/Optik benötigt neue Kalibrierung. Mit `tools/calibrate_camera.py 'Bilder/*.jpg' --output calibration_neu --square-mm 10` können bereits aufgenommene Schachbrettfotos kalibriert werden; standardmäßig 6×10 innere Ecken, Quadratgröße anpassen. Dieses neue Hilfswerkzeug ist syntaxgeprüft, nicht mit einer realen Kamera validiert.
- **Bildauswertung:** `camera.evaluate_image=true` aktiviert die historische Erkennung der Schale und 16 Markierungen. Fehler darin beenden die Spannungsauswertung nicht. Die absolute Bildorientierung und die Schalenmaße müssen am konkreten Aufbau überprüft werden.
- **Roboter:** `robot.enabled=true` und Host eintragen. Geometrie, Ablagen und Greifer-ID stammen aus dem letzten Skript. Diese Werte sind historische Konfiguration, keine vermessene Freigabe des heutigen Aufbaus. Der Treiber ist auf das damals verwendete 1108-Byte-Realtime-Paket an Port 30003 begrenzt. Greifer-Skripte sind ergänzt. Nach jeder Objektmessung werden alle Phantome zurückgebracht. Die geometrische Rasterplatzierung bleibt experimentell; ein zulässiger 2D-Platz garantiert keine kollisionsfreie Roboterbahn.
- **Füllstand:** `water_level.enabled=true` und Port eintragen. Altes serielles Protokoll und Zeitablauf sind erhalten, mit Zeitbegrenzung und Pumpen-Stopp im Fehlerpfad. Die Firmware dieses Controllers fehlt im Originalarchiv.

Ein Abbruch schaltet Generator/MUX nach Möglichkeit ab und schließt Verbindungen. Ein Roboter wird bei Fehlern nicht automatisch auf eine neue Rückfahrbahn geschickt; Schließen der TCP-Verbindung ist kein zugesicherter Bewegungsstopp.

## Orientierung im Paket

| Pfad | Inhalt |
|---|---|
| `eit/__main__.py` | Gemeinsamer Kommandozeileneinstieg |
| `eit/acquisition.py` | Messablauf aus dem Stand 23.02.2023 konsolidiert |
| `eit/evaluation.py` | Segmenterkennung und Amplituden-/Phasenauswertung |
| `eit/reconstruction.py`, `eit/image_reconstruction_model.py` | Integrierter ConvNet-Rekonstruktionspfad |
| `eit/drivers/` | HM8150, MUX und Füllstand |
| `eit/robot/` | Roboter, Greifer, Phantomgeometrie und URCAP-Skripte |
| `eit/camera.py`, `eit/evaluation_image.py` | Webcam und optische Referenzauswertung |
| `models/` | Extrahierte Netzgewichte; neueres FC-Modell als experimentelle Alternative |
| `calibration/` | Überlieferte Kamera-Kalibrierdaten |
| `firmware/` | Unveränderte ältere MUX- und Kameratrigger-Sketches |
| `docs/` | Befunde, Herkunft, Varianten, Referenzen und Testergebnisse |
| `originals_deduplicated.zip` | Alle unterschiedlichen Originaldateien, unverändert und nach SHA-256 dedupliziert |

`python tools/restore_originals.py ORIGINALDATEIEN` stellt alle 145 ursprünglichen Nutzdateipfade einschließlich der Dubletten wieder her; das verschachtelte ZIP wird dabei als entpackter Ordner rekonstruiert. Die ursprünglichen ZIP-Container selbst werden nicht byteidentisch nachgebildet. Historische Skripte können beim Start oder Import unmittelbar Geräte ansteuern und gehören nicht zum aktiven Startpfad.

Tests nach Installation von `requirements-dev.txt`: `python -m pytest -q`. Details: `docs/PRUEFUNG.md`. Autorenhinweise sind im Originalarchiv vollständig erhalten; für fremde Bibliotheken gelten deren eigene Lizenzen.
