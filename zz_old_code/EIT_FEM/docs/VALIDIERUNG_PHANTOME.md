# Prüfung der Phantom-Erweiterung 0.2.0

Geprüft am 8. Oktober 2026 (UTC). Dies sind numerische und funktionale Prüfungen,
keine experimentelle Validierung von Schalenmessungen mit Phantomen.

## Umgebung und automatische Tests

Python 3.12.14, Linux; OPENBLAS_NUM_THREADS=1.

- numpy 2.3.5
- scipy 1.17.0
- matplotlib 3.10.8
- gmsh 4.15.2
- scikit-fem 12.0.2
- pytest 9.1.1

`python -m pytest -q`: **21 bestanden**, 131,10 s. Enthalten sind die bisherigen
CEM-Prüfungen sowie reproduzierbare Zufallsplatzierung, Abstände, Rasterflächen,
Orientierung, Rotation beider Messachsen, Normierungs- und Phasenmasken,
Wiederaufnahme, konforme Materialregionen und der numerische Isolatorgrenzfall.
Bei der Entwicklung wurde eine unbeabsichtigte Änderung der Originalgeometrie
beim Rotieren gefunden und behoben; ein Regressionstest deckt diesen Fall ab.
Das NumPy-Ladebeispiel wurde mit Rotation und optionalen Phasen ausgeführt.
Zusätzlich lief der CLI-Befehl `dataset` vollständig mit einer zufälligen
Einobjekt-Szene im gröberen P1-Modell (32/16 Kontakte, 25.201 Tetraeder,
18,8 s); `--resume` übersprang danach das fertige Sample korrekt.
Auch dessen Loader lieferte die zugehörige Basis-ID und den unveränderten Split.

## Ein Phantom, produktive P2-Ausgangskonfiguration

Kreis: Mittelpunkt (20, 15) mm, Durchmesser 25 mm; volle Flüssigkeitshöhe.
32 physische Kontakte, 16 aktive, 1,696 mA RMS, sigma=0,557293 S/m,
einheitliches z=0,00343424 Ohm m², Phantomleitfähigkeit=1e-5 mal Hintergrund.
Die homogene Referenz wurde jeweils auf demselben Netz berechnet.

| Prüfung | Ergebnis |
| --- | --- |
| Basisnetz | 67.523 Tetraeder, 113.265 FEM-Freiheitsgrade |
| Feineres Netz, Längenskala 0,8 | 112.108 Tetraeder, 181.950 Freiheitsgrade |
| Relative L2-Änderung der normierten Signale bei Verfeinerung | 0,11684 % |
| Maximale absolute Änderung von A/A0−1 | 2,1244e-5 |
| Größter Betrag von A/A0−1 im Basisnetz | 0,0146204 |
| Phantomvolumenfehler Basis / feiner | 0,374 % / 0,237 % |
| Laufzeit Basis / feiner einschließlich Referenz und Vernetzung | 170 s / 187 s |

Relative L2-Änderung bedeutet ||x_fein−x_basis||₂ / ||x_basis||₂ über die gültigen
Messwerte. Die Prozentangabe bezieht sich auf das kleine normierte
Änderungssignal, nicht auf die gesamten absoluten Elektrodenspannungen.
Die Zeiten sind Einzelmessungen auf dem Ausführungsrechner, keine Prognose
für den Mess-PC; unterschiedliche Auslastung beeinflusst sie.
Strombilanz, Reziprozität und lineares Residuum erfüllten die Prüfgrenzen.
Der maximale relative Elektrodenstromfehler lag in diesen Rechnungen unter 7e-12.

## Physisch gedrehte FEM-Geometrie

Dasselbe Phantom wurde um 22,5 Grad gegen den Uhrzeigersinn gedreht,
neu vernetzt und erneut simuliert. Vergleich mit dem zyklischen Verschieben
**beider** Achsen der ursprünglichen 16×16-Matrix um einen Index:

- Relative L2-Abweichung der normierten Signale: **0,0333033 %**.
- Maximale absolute Abweichung von A/A0−1: **5,1417e-6**.

Damit ist für diesen Fall sowohl Drehrichtung als auch Matrixzuordnung geprüft.
Die verbleibende Differenz enthält Netz-/Diskretisierungseffekte.

## Vier getrennte Materialregionen

Zusätzliche Rechnung mit vier Kreisen und gröberem P1-Netz:
Mittelpunkte (−22,−22), (22,−22), (−22,22), (22,22) mm;
Durchmesser 20, 25, 15, 20 mm. 30.578 Tetraeder, Laufzeit 72,7 s.
Alle Konsistenzprüfungen bestanden; Phantomvolumenfehler 0,552 %, 0,385 %,
0,958 % und 0,546 %. Maximaler Betrag des normierten Signals: 0,0308268.
Dies prüft insbesondere die CAD-Zuordnung aller vier Körper. Es ist kein
P2-Konvergenznachweis für dicht gepackte Vierkörper-Szenen.

## Mitgelieferte Ergebnisse und Grenzen

`example_phantoms/single` enthält die kompakte P2-Basisrechnung einschließlich
1024er-Maske. `example_phantoms/four_objects` enthält die zusätzliche gröbere
P1-Rechnung; deren Konfiguration ist deshalb nicht die produktive Vorgabe.
Volle 3D-Netze und Potentialfelder sind aus diesen Beispielen weggelassen.
Die ursprünglichen Metadaten der Rechnungen bleiben unverändert.
Weitere Kennzahlen: `example_phantoms/numerical_checks.json`.

Vor einem großen Datensatz sollten einige kleine, große, wandnahe und dicht
gepackte Szenen separat verfeinert werden. Die vorliegenden Prüfungen erlauben
keine pauschale Genauigkeitszusage für jede zufällige Konfiguration. Experimentelle
Phasen, Rauschen, Leitfähigkeitsvariation und Relaisfehler sind hier nicht kalibriert.
