# Prüfung und Aussagegrenzen

Die abschließende Testsuite umfasst **19 bestandene Tests** (`test_results.txt`, maschinenlesbar auch `test_results.xml`). Sie läuft unter Python 3.12; die tatsächlich verwendeten Versionen stehen in `test_environment.txt` und sind in `requirements.txt` festgeschrieben.

| Bereich | Nachweis | Aussagegrenze |
|---|---|---|
| Originalbestand | Alle 84 Python-Dateien per AST geparst; SHA-256 aller 145 Nutzdateien; Dubletten-/Import-/Dateireferenzinventur | Kein Ausführen historischer Hardwareprogramme |
| Spannungsanalyse | Synthetische 16-Kanal-Signale bei 1000, 1234 und 5000 Hz; bekannte Amplitude/relative Phase bis 1e-7 absolut verglichen | Keine realen Roh-CSV-Messungen vorhanden |
| CSV | Null/eine/zwei Kopfzeilen; falsche Zeitstempel; Kanalvertauschung; ungültige Zuordnung | Neuere Logic-2-Exportformate nicht unterstützt |
| Segmente | Fehlende und mehrdeutige GND-Abschnitte sowie falsche Reihenfolge abgelehnt | Schwellwerte/Signalqualität am Aufbau zu prüfen |
| Vorverarbeitung | 208er-Maske entspricht dem historischen Literal; Standardisierung gegen unabhängige NumPy-Rechnung | Trainingsdatenerzeugung unbekannt |
| ConvNet | Echte extrahierte Gewichte strikt geladen; endliches 64×64-Bild; Wiederholung bitgleich auf Test-CPU; keine Mutation gespeicherter Statistiken | Kein Ground-Truth-Vergleich, keine Güteaussage |
| Legacy-BatchNorm | Inferenz möglich ohne Änderung des State-Dicts | Andere Ergebnisse als `eval`; wissenschaftlich separat beurteilen |
| FC-Netz | Rekonstruierte Parameteranordnung lädt strikt; 208→4096 Vorwärtslauf | Vorverarbeitung und letzte Aktivierung nicht belegt |
| Messablauf | Referenz+Objekt mit simuliertem Generator/MUX/Saleae, echten Auswertefunktionen und echtem ConvNet; Dateien und Sessionstatus kontrolliert | Keine reale Saleae-Anwendung oder USB-Geräte |
| Fehlerpfad | Generator-Aus/MUX-Reset auch bei Schaltfehler; Ausgabeordner wird nicht überschrieben | Kein Nachweis physischer Schaltzustände bei Kabelbruch |
| Imports | Hardwarezugriffe beim Import durch blockierte Socket-/Serial-Konstruktoren ausgeschlossen | Konstruktoren bei expliziter Benutzung dürfen Geräte öffnen |
| Roboterkommunikation | TCP-Fragmentierung, EOF und unbekannte Paketlängen mit simuliertem Socket | Reale Controller-Pakete/-Version nicht verfügbar |
| Phantomplatzierung | Ellipse, Dreieck, Rechteck nacheinander auf Raster platziert; endliche Positionen im Schalenbereich | Kein vollständiger Kollisions-/Greifer-/Bahnbeweis |
| Durchgängige Offline-Demo | CSV → AP → ConvNet mit realen Gewichten erfolgreich | Synthetischer Eingang ist kein physikalisches Vorwärtsmodell |
| Historische AP-Beispiele | Zwei originale 16×16×2-Arrays als technisches Testpaar in beiden BatchNorm-Modi ausgeführt | Unbekannte Referenz-/Objektidentität |
| Kamera/Füllstand/Arduino | Quelltextprüfung und gezielte Fehlerbehandlung; Python syntaktisch geprüft | Kamera, Pumpe und Firmware nicht real getestet; Arduino nicht kompiliert |

Ein Lauf am Messaufbau ist der nächste notwendige Nachweis. Sinnvolle erste Daten sind: mehrere Leerreferenzen unter unveränderten Bedingungen, anschließend ein einzelnes bekanntes Phantom an wenigen eindeutig dokumentierten Positionen. Dadurch lassen sich Kanalzuordnung, Reproduzierbarkeit und die beiden BatchNorm-Modi fachlich beurteilen.

## Externe Primärreferenzen

- [Saleae: Legacy Logic 1.x Automation](https://www.saleae.com/support/extensions-api/automation-api/automation-legacy-logic1) – getrennte Legacy-Schnittstelle und Aktivierung des Socket-Servers.
- [python-saleae: API-Dokumentation](https://python-saleae.readthedocs.io/en/latest/) – `Saleae`, Sampling, aktive Kanäle und `export_data2`.
- [PyTorch: Save and Load the Model](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html) – State-Dict und `eval()`.
- [PyTorch: torch.load](https://docs.pytorch.org/docs/stable/generated/torch.load.html) – Gerätezuordnung und `weights_only`.

Projektbezogene Befunde stützen sich auf die mitgelieferten Quellen und Gewichte; die Webreferenzen ersetzen deren Analyse nicht.
