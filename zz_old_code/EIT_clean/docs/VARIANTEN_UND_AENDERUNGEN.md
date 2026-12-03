# Variantenentscheidung und Reparaturen

## Umfang und Herkunft

Das äußere ZIP enthält ein weiteres ZIP: `achim_EIT_Deniz/aktuelle codes_final_23.02.2023.zip.zip`. Nach dem Entpacken liegen 145 Nutzdateien vor; zusätzlich existiert dieser innere Archivcontainer. Unter den Nutzdateien sind 84 Python-Dateien mit 60 verschiedenen SHA-256-Inhalten. Über alle Dateitypen bleiben 114 unterschiedliche Inhalte. Alle 84 Python-Dateien konnten syntaktisch geparst werden; das bedeutet ausdrücklich nicht, dass alle historischen Programme ausführbar sind.

Die Auswahl des Februar-Stands wird durch die **inneren ZIP-Zeitstempel** gestützt: `Measurement4_automated.py` ist vom 23.02.2023, 16:52:10, `RoboticArm.py` vom gleichen Tag, 16:50:38. Die Namen allein wären dafür nicht ausreichend. `final_archive_dates.json` enthält sämtliche inneren Zeitstempel. Im Folgenden bezeichnet `final` diesen entpackten Archivinhalt.

`inventory.csv` ordnet jede Originaldatei einem unveränderten Archivmitglied mit SHA-256 zu. `code_audit.csv` und `reference_index.md` erfassen alle Python-Importe und literalen Dateiverweise. `variants.diff` dokumentiert Unterschiede zwischen gleichnamigen Originaldateien; es ist kein Patch auf den neuen Code. `restoration.patch` enthält dagegen die Änderungen an übernommenen Modulen.

## Welche Variante gilt?

| Gruppe | Entscheidung und wesentlicher Unterschied |
|---|---|
| `HM8150.py`, `MUX.py` | Je vier byteidentische Kopien. Gemeinsame Basis übernommen, explizite Fehler und Aufräumen ergänzt. |
| `camera.py` | Vier identische Dateien: serieller Arduino-Kameratrigger, keine Webcam. Erhalten im Originalarchiv; jüngster Workflow benutzt `webcam.py`. |
| `CameraTrigger.ino` | Zwei identische Kopien, einmal unter `firmware/`. |
| `evaluation.py` | Final: 0,05 V statt früher 0,2 V, 75 ms statt ursprünglich 10 ms, mittiger Auswertebereich. Diese letzten Parameter übernommen. |
| `evaluation_image.py` | Final: Außendurchmesser 128 mm, Wand 5,45 mm; früher 129,3/5,0 mm. Final wählt größte Kontur; die automatische Stapelauswertung beim Import entfällt. |
| `measurement.py` in final | Byteidentisch mit `For_Achim/measurement_manual (Kopie 1).py`. Kein Nachfolger des jüngsten automatisierten Ablaufs. Enthält noch GND=1. |
| `Measurement1/2/3_automated.py` | Entwicklungsschritte mit alten Phantom-APIs. Archiviert, nicht mit der letzten Geometrieklasse vermischt. |
| `Measurement4_automated.py` | Führender integrierter Ablauf: mehrere Phantome, kalibrierte Webcam, Füllstand, Rekonstruktion. Zum gemeinsamen konfigurierbaren Runner konsolidiert. |
| `measurement_automated.py` | Älterer Ein-Phantom-Ablauf; final ersetzt die direkte OpenCV-Kamera durch Webcam-Klasse, benutzt aber ältere Phantom-Methoden. |
| `Class_Phantom.py` | Letzte Fassung mit Ellipse, Dreieck und Rechteck. Ältere einzelne Klasse `Phantom` ist keine kompatible Alternative. |
| `RoboticArm.py` | Letzte Mehrphantom-Fassung; Netzwerk-/Greiferinitialisierung aus dem Import entfernt. |
| `UR3.py` | Jüngste Variante ergänzt Z-Rotationsumrechnung und längeren Watchdog. Gegenüber For_Achim praktisch nur aktiver Wildcard-Import verschieden. Kommunikationsfehler separat repariert. |
| `GripKit.py` | Final: 10 statt 5 s Timeout und interaktive Verlustmeldung. Neue Fassung bricht beim Greifverlust mit Fehler ab. |
| `watchdog.py` | Drei identische Kopien. Im alten Roboterpfad benutzt; der neue Empfänger verwendet Condition/Socket-Timeout statt wiederholter Timer. Datei als Herkunftsbestand erhalten. |
| `image_reconstruction_model.py` | Final und Ayman-November byteidentisch. Gewichte fehlen in final, werden aus Ayman ergänzt. |
| `image_reconstruction.py` | Final vs. Ayman-November: Leerraum und Schwellwert der unbenutzten Nachbearbeitung. Laufende Vorverarbeitung identisch. |
| `For_Ayman/01.02.2023/model.py` + `119.pt` | Andere Architektur, nicht integriert und nicht exakt zueinander passend. Siehe Rekonstruktionsbericht. |
| `webcam.py` / `Webcam.py` / `WebcamCode.py` | Unterschiedliche Dateien! Klein geschrieben ist die produktive Klasse; die anderen sind manuelle Versuche. Namenskollision auf Windows durch klare Modulnamen beseitigt. |
| `Leveling_alt.py` / `Leveling.py` | Gleicher Regelungsansatz; alt führt Ablauf direkt aus, final kapselt ihn, verbindet sich aber weiterhin beim Import. Neuer Treiber verbindet explizit und begrenzt die Laufzeit. |
| `Messung_Test1.py`, `debug*.py`, `manual_measurement.py`, `Manuelle_Messung2.py` | Verschiedene Verdrahtungs-/Spannungsdiagnosen, keine austauschbaren Messprogramme. Einige verwenden GND=1 und DMM=3; das kollidiert mit späterem GND=3. Nur archiviert. |
| `ElektrodenAuswertung.py`, `untitled0.py` | Historische Visualisierung/Normierung, teils fehlende manuelle Messdateien. Die mitgelieferten AP-Beispiele sind unter `examples/` verfügbar. |
| `EIT_aus_nishome_mss/.../Hauptprogramm.py`, `switch.py`, `control.py` | Früherer BK891-/LCR-Zweig, nicht der HM8150/Saleae-Pfad. `BK_Precision_serial` fehlt; Hauptprogramm referenziert außerdem `BK_Precision` ohne passenden Import und behandelt ein Modul wie einen Konstruktor. Nicht als aktuelle Basis übernommen. |
| Roboter-Demos | Mehrfach identische UR3-/Greifer-/Bewegungsbeispiele; andere feste Koordinaten und Abläufe. Im Originalarchiv erhalten. |
| CAD/ANSYS-Dateien, Core-Dumps, DEADJOE | Inventarisiert, byteverglichen und erhalten; nicht als ausführbarer Python-Bestand behandelt. CAD wurde nicht in ANSYS geöffnet; Core-Dumps liefern hier keinen verlässlichen Umgebungs-Lock. |

## Behobene konkrete Probleme

- **Fehlende Ressourcen:** ConvNet-Gewichte und drei URCAP-Greifer-Skripte ergänzt. Kalibrierdateien auf feste Paket-/Konfigurationspfade umgestellt.
- **Rekonstruktionsstart:** Trainingscontainer korrekt ausgewertet; reine State-Dicts, striktes Laden, float64 vor dem Laden, `eval()` und `inference_mode()`. Nullvarianz, falsche Form, fehlende Referenz und unbekannte Modi werden abgefangen. Keine stillschweigende FC-Austauschannahme.
- **Auswertung:** Hart codierten 5000-Hz-FFT-Index durch tatsächliche Anregungsfrequenz ersetzt; Abtastrate über Zeitdifferenzen; konsistente Signalformprüfung; keine automatische unkontrollierte 10-fach-Dezimierung mehr. Kohärente Daten per FFT, sonst Sinus-/Kosinus-/DC-Ausgleich bei exakter Frequenz. Amplituden bleiben Scheitelwerte in V, Phasen relativ zur Stromelektrode in rad.
- **Segmentierung:** Erste/letzte Messung darf nicht mit stromlosen Vor-/Nachlaufabschnitten verschmelzen. Aktivitätsmaske ergänzt; fehlende, mehrdeutige, überlappende oder vertauschte GND-Segmente ergeben eine Diagnose. 75-ms-Einschwingbereich und 0,05-V-Schwelle bleiben konfigurierbar. Die fachliche Konvention bleibt erhalten, die Zahlen müssen an echten Rohdaten dennoch regressionsgeprüft werden.
- **Messung:** Gemeinsamer Runner statt mehrerer inkompatibler Skripte. Explizite Ports, alle 16 Analogkanäle gesetzt, ganzzahlige Sampleanzahl, längeres Aufnahmefenster, Fehler nach ausgeschöpften Exportversuchen, Rohdaten vor Auswertung, neuer Ausgabeordner, Metadaten, Generator/MUX-Cleanup.
- **Optionale Geräte:** Manuelle Messung benötigt weder Roboter noch Füllstand noch Kamera. Vorher öffneten deren importierte Module trotzdem Geräte. Die Bildauswertung ist ein separater optionaler Schritt.
- **Webcam:** Fehlgeschlagene Frames werden erkannt; kalibrierte ROI verwendet jetzt dieselbe neue Kameramatrix wie die Entzerrung. Auflösung wird nicht durch bloßes Hochskalieren vorgetäuscht. Schreibfehler bei Bildern werden gemeldet.
- **Optische Auswertung:** Fehlende Konturen/Markierungen und ungültige ROI abgefangen; Ausgabeordner angelegt; BGR/RGB-Darstellung korrigiert. Winkelberechnung vermeidet Division durch null und erhält die historische Orientierung modulo 180°; absolute Orientierung bleibt offen.
- **Roboter-TCP:** Header und Nutzdaten vollständig lesen, Gesamtlänge minus vier Headerbytes; `sendall`; unerwartete Paketformate explizit ablehnen; sauberer Threadabschluss statt nicht existierendem `thread.abort()`. Bewegung-/I/O-Wartezeiten begrenzt, reine Orientierungsbewegungen beim Erreichen berücksichtigt.
- **Phantomgeometrie:** `np.int0` ersetzt; tatsächlich defekten Erstplatzierungszweig des Rechtecks korrigiert (falsche Argumentzahl und Maske als Kontur übergeben); leere Positionsmenge diagnostiziert; Außenbereich sauber als Nullmaske; Plot-Achse an die zugehörige Figure gebunden. Rasterabstände und physische Greifergeometrie nicht neu kalibriert.
- **Automatische Sequenz:** Alle Phantome nach jedem Scan zurückbringen, bevor Auswertung und neue Positionserzeugung beginnen. Das ersetzt das historische Zwischenhalten von Phantom 0 im Greifer. Mehr Bewegungen, dafür eindeutiger Zustand zwischen den Scans. Auf realem Roboter noch nicht getestet.
- **Füllstand:** Expliziter Port, Sensorwerte prüfen, Gesamtzeitlimit, Pumpenstopp und Servoabschluss im Fehlerpfad. Die alten 25/20/28/10/14-s-Zeitkonstanten bleiben als historische Werte erhalten.

## Offene Voraussetzungen

Die Treiber für Saleae und serielle USB-Geräte, die Logic-1.x-Anwendung, Roboter-Controller-/URCAP-Versionen und die Füllstands-Firmware liegen nicht bei. Der MUX-Sketch `PortExpander_v2.ino` ist älter als der Python-Changelog: `clear` schaltet dort sofort, `reset` fehlt. Der neue Python-Reset verwendet deshalb `clear` + `update`, aber die tatsächlich aufgespielte Firmware muss am Aufbau festgestellt werden. Kein Firmware-Upload wurde ausgeführt.

Die Messnotizen vom 21.10.2022 dokumentieren auffällige GND-Werte an E13 und den Wechsel von GND-Kanal 1 auf 3 mit zusätzlichem lila Draht. Das erklärt den Widerspruch zwischen älteren Skripten und dem letzten Ablauf. Es ist keine allgemeingültige Hardwarebelegung.

Geometrie-Widerspruch: Roboterklasse/letzter Ablauf nehmen 116 mm Innendurchmesser an, die optische Auswertung ergibt aus 128 mm Außenmaß und 5,45 mm Wand **117,1 mm**. Diese Werte wurden nicht stillschweigend vereinheitlicht. Die Phantomklasse reduziert den Radius tatsächlich um 6 mm, obwohl ältere Kommentare andere Abstände nennen.
