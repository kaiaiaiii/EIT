# EIT-Code: Ergebnis der Aufbereitung

**Der führende Stand ist tatsächlich das Archiv vom 23.02.2023. Die Rekonstruktion war in `Measurement4_automated.py` bereits integriert.** Das Paket ergänzt fehlende Ressourcen, vereinheitlicht den Einstieg und repariert nachgewiesene Softwarefehler.

## Das Wichtigste

- **84 Python-Dateien, 60 verschiedene Inhalte.** Insgesamt 145 Nutzdateien, nach byteweiser Deduplizierung 114 unterschiedliche Inhalte. Alle Originalvarianten bleiben unverändert in `originals_deduplicated.zip` erhalten, mit Herkunft und Prüfsummen.
- **Das integrierte November-ConvNet ist wieder ausführbar.** Seine `model.pt` fehlt im letzten Archiv, liegt aber im Ayman-Ordner. Sie enthält einen Trainings-Checkpoint statt der vom alten Loader erwarteten reinen Gewichte. Dieser Widerspruch ist behoben.
- **Das Februar-FC-Netz ist eine andere Entwicklungslinie.** `119.pt` erwartet 208 statt der in `model.py` definierten 256 Eingänge; außerdem passen die letzten Normalisierungsparameter nicht. Keine Messintegration gefunden. Gewichte und kompatible experimentelle Parameteranordnung sind erhalten, ohne unbekannte Vorverarbeitung als gesichert auszugeben.
- **Für den Ersatzrechner ist Saleae Logic 1.x wesentlich.** Die alte Python-Schnittstelle ist nicht mit der Logic-2-Automation austauschbar. Roboter, Kamera und Füllstandsregelung sind zunächst optional; reine Auswertung und Rekonstruktion funktionieren ohne Geräte.
- **19 automatisierte Tests bestanden**, zusätzlich durchgängige Offline-Demo und technische Vorwärtsläufe mit Original-AP-Dateien. Reale Messung und physikalische Rekonstruktionsqualität sind noch nicht validiert.

## Wie die Teile zusammengehören

```mermaid
flowchart TD
    M["Messablauf: acquisition.py"] --> H["HM8150 + MUX + Saleae"]
    H --> D["Rohdaten: EIT_XXXX.csv"]
    D --> A["evaluation.py: Amplitude und Phase"]
    A --> R["reconstruction.py: Referenzabzug und Netz"]
    W["ConvNet-Gewichte aus Ayman 2022"] --> R
    R --> O["64×64: NPY, CSV und PNG"]
    M --> C["Optionale Webcam"]
    C --> B["evaluation_image.py: optische Referenz"]
    P["Optional: Roboter und Füllstand"] --> M
```

Die elektrische Auswertung liefert ein Array `(16,16,2)`: Einspeisemuster/GND-Elektrode × Spannungselektrode × Amplitude/Phase. Das ConvNet verwendet die Differenz zur Leerreferenz, ausschließlich Amplituden, eine 208er-Maske und anschließende Standardisierung. Die Kamera liefert eine unabhängige optische Referenz; sie ist kein Netzeingang.

## Wichtige wiedergefundene Details

| Befund | Konsequenz |
|---|---|
| `notes.txt` vom 21.10.2022 beschreibt auffälliges GND-Relais und Wechsel von Kanal 1 auf 3 | Neuester Stand **GND=3** bleibt erhalten; alte Skripte mit GND=1 nicht blind verwenden |
| Greifer erwartet drei `URCAP_Skripte/*.script`, die im finalen ZIP fehlen | Aus dem älteren Roboterordner ergänzt |
| Vier Kamera-Kalibrierdateien vom 02.02.2023 vorhanden | Gesichert; bei Ersatzkamera neu kalibrieren |
| MUX-Firmware im Archiv kennt kein `reset` und schaltet `clear` sofort | Python-Reset kompatibel aus `clear` + `update`; tatsächlich installierte Firmware prüfen |
| Füllstands-Firmware und BK891-Python-Treiber fehlen | Füllstand benötigt vorhandenen Controller; alter LCR-Zweig bleibt Archivbestand |
| Altes ConvNet läuft ohne `eval()` | Neuer Standard verwendet gespeicherte BatchNorm-Statistik; Vergleichsmodus `legacy_batch` vorhanden, Ergebnisse unterscheiden sich |
| Keine Roh-CSV-Messungen und keine eindeutig beschrifteten Referenz-/Phantompaare | Noch keine belastbare Aussage zur Rekonstruktionsgüte möglich |

## Start

Nach dem Entpacken in `EIT_clean`, vorzugsweise in einer Python-3.12-Umgebung:

```bash
python -m pip install -r requirements.txt
python -m eit doctor
python -m eit demo --output demo_output
```

Für den ersten Hardwarelauf `config.example.json` nach `config.json` kopieren, Generator-/MUX-Ports und Verdrahtung prüfen; danach:

```bash
python -m eit measure --config config.json --output Messung_neu --count 2
```

Das erfasst eine Leerreferenz und eine Messung mit manuell platziertem Phantom. Alle Ausgabeverzeichnisse sind neu anzulegen. Weitere Anleitungen stehen in `README.md`.

## Nachweise im Paket

| Dokument | Inhalt |
|---|---|
| `docs/VARIANTEN_UND_AENDERUNGEN.md` | Auswahl jeder Codefamilie, Reparaturen und verbleibende Lücken |
| `docs/REKONSTRUKTION.md` | Beide Netze, Integration, Vorverarbeitung und BatchNorm-Unterschied |
| `docs/PRUEFUNG.md` | Was tatsächlich getestet wurde und was offenbleibt |
| `docs/inventory.csv`, `code_audit.csv`, `reference_index.md` | Vollständige Herkunft, Dubletten, Importe und Dateireferenzen |
| `docs/variants.diff`, `restoration.patch` | Originalvarianten bzw. Änderungen übernommener Module |

Primärreferenzen: [Saleae Legacy-Automation](https://www.saleae.com/support/extensions-api/automation-api/automation-legacy-logic1), [PyTorch-Modellladen und Evaluationsmodus](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html). Die Aussagen zum EIT-Projekt sind anhand der Originalquellen und der mitgelieferten Checkpoints belegt.
