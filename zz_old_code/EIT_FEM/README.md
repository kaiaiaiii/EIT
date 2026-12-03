# EIT-FEM 0.2.0: Phantomplatzierung und Trainingsdaten

Erweiterung der bisherigen homogenen 3D-CEM-Simulation. Erzeugt 0–4 senkrechte,
kreisförmige Kunststoffphantome, geometrieangepasste FEM-Netze, die zugehörigen
Elektrodenspannungen und Referenznormierungen sowie geometrische Zielbilder.
Noch kein neuronales Netz oder Netztraining. Die Messsoftware bleibt unabhängig.

## Schnellstart

Das ZIP enthält ein vollständiges Projekt im Ordner `eit_fem`. Den Projektordner
vor dem Anlegen der virtuellen Umgebung endgültig benennen. Eine vorhandene
`.venv` nicht aus dem alten Projekt kopieren: Aktivierungs- und Startskripte
enthalten absolute Pfade.

In diesem Ordner eine separate FEM-Umgebung anlegen. Auf deinem Messrechner ist
Python 3.11 unter folgendem Pfad bekannt:

```bash
/nishome/achim/anaconda3/bin/python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tested.txt
python -m pip install -e ".[test]"
```

Auf einem anderen Rechner stattdessen einen vorhandenen Python-3.11- oder
Python-3.12-Interpreter verwenden (`python3.11 -m venv .venv`). PyTorch und eine
GPU werden für dieses Paket nicht benötigt. Unter Ubuntu benötigt Gmsh ggf.:

```bash
sudo apt install libglu1-mesa libxft2
```

Zunächst nur die zufällige Platzierung ansehen, ohne FEM-Rechnungen:

```bash
python -m eit_fem place --config configs/phantom_dataset.json \
  --output results/platzierung --count 20 --seed 20261008
```

Ein definiertes Phantom vollständig simulieren:

```bash
OPENBLAS_NUM_THREADS=1 python -m eit_fem phantom \
  --config configs/phantom_single.json --output results/einzelphantom \
  --save-highres
```

Ein kleines Trainingsdaten-Pilotset rechnen:

```bash
OPENBLAS_NUM_THREADS=1 python -m eit_fem dataset \
  --config configs/phantom_dataset.json --output results/pilot \
  --count 20 --seed 20261008
```

Die Beispielrechnung und Vorschaubilder unter `example_phantoms/` erlauben die
Prüfung der Ausgabe, bevor du eine eigene FEM-Rechnung startest. Für die erste
Version sind Minuten pro Konfiguration möglich; konkrete Prüfwerte stehen in
`docs/VALIDIERUNG_PHANTOME.md`. Zunächst klein anfangen und die Laufzeit auf dem
Zielrechner bestimmen. Die 1024er-Rasterung ist dabei nicht der Hauptaufwand.

## Geometrie und Material

Die Schale bleibt dreidimensional: 120 mm Innendurchmesser, 20 mm Flüssigkeitshöhe,
32 Kontakte mit 5 mm Durchmesser bei z=10 mm, davon die geraden 16 aktiv.
Die ungeraden Kontakte bleiben elektrisch schwebend. Elektrode 0 liegt bei
12 Uhr, die Nummerierung läuft gegen den Uhrzeigersinn. Die Anregung erdet
Messkanal i und speist an (i+1) modulo 16 ein; alle Spannungen sind gegen diese
jeweilige GND-Elektrode definiert.

Jedes Phantom ist ein Zylinder von z=0 bis z=20 mm. Der Querschnitt bleibt über
die Höhe konstant; unter dem Phantom gibt es keinen Elektrolytspalt.
Alle Längen der Konfiguration sind in **Metern**.

Ein einzelnes Objekt wird so definiert:

```json
"phantoms": {
  "objects": [
    {"shape": "circle", "center_m": [0.020, 0.015], "diameter_m": 0.025}
  ],
  "conductivity_ratio": 0.00001,
  "relative_permittivity": 3.0,
  "wall_clearance_m": 0.003,
  "object_clearance_m": 0.004
}
```

Die Objektliste darf leer sein oder bis zu vier Objekte enthalten. Ellipsen und
Polygone sind in dieser Version noch nicht implementiert. Bei manuellen Szenen
sind auch andere positive Durchmesser erlaubt, solange die Geometrie passt;
10–50 mm ist der Bereich der **Zufallserzeugung**.

`conductivity_ratio` ist sigma_Phantom / sigma_Elektrolyt. Ein kleiner positiver
Wert nähert einen Isolator an und erhält ein reguläres, leitfähigkeitsbasiertes
FEM-System. Null ist deshalb unzulässig. Der Wert ist kein gemessener
PLA-Materialparameter. Die Veränderung von 1e-3 auf 1e-5 wird numerisch geprüft;
für stark andere Geometrien sollte die Sättigung erneut kontrolliert werden.

Die aktuelle Ausgangskonfiguration verwendet:

| Parameter | Wert / Bedeutung |
| --- | --- |
| Frequenz | 5 kHz |
| Strom | 1,696 mA RMS, entsprechend 2,398506 mA Scheitel |
| Hintergrund-Leitfähigkeit | 0,557293 S/m, effektiver bisheriger Referenzfit |
| Spezifische Kontaktimpedanz | 0,00343424 Ohm m², ein gemeinsamer effektiver Wert |
| FEM | P2-Tetraederelemente auf linearem geometrischem Netz |
| Komplexe Rechnung | zunächst ausgeschaltet |

Der Strom wurde zuvor unter Last mit DMM gemessen und wird hier übernommen.
Die beiden Fitparameter sind keine unabhängigen Materialmessungen und kein neuer
Fit der zuletzt geänderten GND-Beschaltung. Eine weitere Kalibrierung kann über
die Konfiguration erfolgen, ohne den Generator zu verändern. Es werden keine
individuellen Elektrodenfehler und keine Relaisausfälle modelliert.

`configs/reference.json` ist ebenfalls auf diese Ausgangswerte aktualisiert.
Die ursprünglichen, noch unkalibrierten Werte stehen ausdrücklich nur in
`configs/reference_v010_legacy.json`; das historische Prüfprotokoll verwendet diese.

## Platzierung

`configs/phantom_dataset.json` enthält eine leere Objektliste und zusätzlich:

```json
"sampling": {
  "count_weights": [0.08, 0.23, 0.23, 0.23, 0.23],
  "diameter_min_m": 0.010,
  "diameter_max_m": 0.050,
  "max_scene_attempts": 500,
  "max_position_attempts": 1000,
  "split_fractions": [0.8, 0.1, 0.1]
}
```

Die fünf Gewichte gelten für 0, 1, 2, 3 und 4 Objekte. Sie werden intern auf
Summe eins normiert. Es handelt sich um Ziehungswahrscheinlichkeiten, nicht um
exakte Quoten pro endlichem Datensatz.

Zunächst wird die Objektzahl festgelegt. Durchmesser werden gleichverteilt
vorgeschlagen; die Objekte werden absteigend nach Größe platziert. Für jeden
Körper werden Mittelpunkte flächengleichverteilt in seinem zulässigen Kreis
vorgeschlagen (`rho = R_zulaessig * sqrt(U)`). Kollisionen und die konfigurierten
Abstände führen zur Zurückweisung. Bei Bedarf wird ein neuer Größensatz für
**dieselbe Objektzahl** gezogen. Es werden keine Körper stillschweigend entfernt.

Das ist ein begrenztes Rejection-Sampling, keine garantiert gleichverteilte
Ziehung aller möglichen Packungen. Die Kollisionsbedingungen und die
Größenreihenfolge verändern die Verteilung akzeptierter Konfigurationen.
Unmögliche Wünsche wie vier 50-mm-Körper mit den angegebenen Abständen führen
nach den begrenzten Versuchen zu einer verständlichen Fehlermeldung.

`seed` und Sample-Index bestimmen die Szene unabhängig von der Reihenfolge der
Bearbeitung. `place` und `dataset` ergeben bei identischer Konfiguration, Seed
und Index dieselben Geometrien. Der Batchmodus lehnt eine bereits gefüllte
manuelle Objektliste ab, statt diese stillschweigend zu verwerfen.

## FEM-Anbindung und Referenznormierung

Gmsh zerlegt das Volumen an den zylindrischen Phantomgrenzen in zusammenhängende
Materialregionen. Hintergrund und Phantome besitzen ein gemeinsames, konformes
Netz; Materialwerte werden anhand der **CAD-Regionen** zugewiesen. Die Zuordnung
beruht nicht auf einer groben Mittelpunktentscheidung für grenzüberschreitende
Tetraeder. `Mesh.material_ids` kennzeichnet Elektrolyt mit 0 und Phantome mit 1…N.

Zuerst wird die leere Referenz auf exakt diesem Netz gerechnet: sämtliche Regionen
erhalten das Hintergrundmaterial. Danach erhalten die Phantomregionen ihren
kleinen Leitfähigkeitswert. Jeder dieser beiden Fälle verwendet eine gemeinsame
Matrixfaktorisierung für alle 16 Anregungen. Zwischen beiden Fällen wird die
erste Faktorisierung freigegeben. Die konstante Höhe erlaubt ein zweidimensionales
Zielbild, obwohl das Vorwärtsproblem wegen der endlichen Kontakte weiterhin 3D ist.

Die zusätzlichen Netzparameter sind:

```json
"phantom_size_m": 0.002,
"phantom_refine_distance_m": 0.006
```

Sie gehören in den vorhandenen Abschnitt `mesh`. Die Phantomgrenzen werden lokal
verfeinert. Ihre geometrische Beschreibung im Netz bleibt stückweise linear,
auch bei quadratischen P2-Ansatzfunktionen; deshalb wird die Abweichung des
Phantomvolumens vom idealen Zylinder protokolliert. Ab 2 % wird der Datensatz als
fehlgeschlagen markiert. Eine kleine Volumenabweichung allein ist noch kein
Nachweis ausreichender Spannungsgenauigkeit.

Gespeichert werden die physikalischen AP-Werte und zusätzlich:

    amplitude_relative[i,j] = A_Phantom[i,j] / A_Referenz[i,j] - 1
    phase_difference_rad[i,j] = wrap(phi_Phantom[i,j] - phi_Referenz[i,j])

Die Phasen sind wie im Messprogramm auf die Einspeiseelektrode bezogen.
GND und Referenzamplituden <= `images.min_amplitude_v` werden maskiert.
Ungültige normierte Werte stehen als NaN im NPZ; sie müssen bei Netzwerknutzung
maskiert werden. Phasen werden zusätzlich bei kleiner aktueller Amplitude
maskiert. Das Ladebeispiel ersetzt ungültige Eingaben durch null und gibt die
Masken separat zurück. Kein NaN soll in ein Netz eingehen.

Alle 16×16-Werte bleiben gespeichert. `legacy_208_mask` erlaubt nachträglich die
bisherige Auswahl ohne i−1, i und i+1. Diese neue Normierung ist nicht automatisch
mit dem alten, bereits trainierten Netz kompatibel.

## Geometrische Zielbilder

```json
"images": {
  "reference_pixels": 1024,
  "training_pixels": 128,
  "min_amplitude_v": 0.000001
}
```

Die exakten Kreismittelpunkte und Durchmesser sind die dauerhafte geometrische
Referenz. Daraus entsteht eine 1024×1024-Binärmaske durch Prüfung der Pixelzentren.
Für 128×128 werden jeweils 8×8 Feinpixel gemittelt; Randpixel enthalten so den
**angenäherten** Phantomflächenanteil. Das sind keine analytisch exakten
Kreis-Pixel-Schnittflächen. Das feine Raster ist bei 120 mm 0,1171875 mm/Pixel,
das Trainingsraster 0,9375 mm/Pixel.

Zeile 0 liegt oben (+y), Spalte 0 links (−x). Der Bildausschnitt ist das zentrierte
Quadrat mit der Schalenbreite. Das Zielbild ist 1 im Phantom und 0 im Elektrolyten.
`dish_fraction` beschreibt separat den Schalenflächenanteil pro Trainingspixel
und kann als Gewicht für die Verlustfunktion dienen. Pixel vollständig außerhalb
der Schale erhalten Gewicht null. Die Rasterauflösung verändert das FEM-Netz nicht.

Die große Maske wird standardmäßig nur kurz zur Rasterung erzeugt. Erst
`--save-highres` speichert sie zusätzlich, komprimiert als uint8. Sie kann jederzeit
aus `config_used.json` neu erstellt werden. Die Auflösungen sind konfigurierbar;
die hohe Auflösung muss ein ganzzahliges Vielfaches der Trainingsauflösung sein.

## Ausgaben

Pro Szene bzw. pro `sample_000000`-Ordner:

| Datei | Inhalt |
| --- | --- |
| `config_used.json` | Vollständige Geometrie und physikalische Konfiguration |
| `sample.json` | Bei Batches: Seed, Index, Basisgeometrie-ID, Split, Platzierungsversuche, Flächenanteil |
| `metadata.json` | Status, Numerikprüfungen, Laufzeit, Konventionen |
| `preview.png` | Geometrie und im FEM-Modus normierte Messmatrix |
| `target.npz` | `phantom_fraction` und `dish_fraction`, standardmäßig 128×128 |
| `target_highres.npz` | Nur mit `--save-highres`: `phantom_mask`, `dish_mask`, standardmäßig 1024×1024 |
| `phantom_AP.npy` | `(16,16,2)`, Scheitelamplitude in V und Phase in rad |
| `reference_AP.npy` | Homogene Referenz auf demselben Netz |
| `measurements.npz` | Komplexe Spannungen, AP, Referenzspannungen/-AP, Masken und Elektrodenzuordnung |
| `normalized.npz` | `amplitude_relative`, `phase_difference_rad`, `valid_mask`, `phase_valid_mask` |

`place` schreibt nur Geometrie, Masken, Vorschau und Metadaten. Erst `dataset`
bzw. `phantom` berechnet Spannungen. Mit `--full-fields` kommen `mesh.msh`,
`mesh.npz` und VTU-Potentialfelder für Anregung 0 hinzu; dies ist zur Diagnose,
nicht als Standardexport für große Datensätze gedacht.

## Rotation und Trainingsaufteilung

Für das ideale Modell sind 16 Drehungen um k×22,5° möglich. Bei Drehung in
Richtung zunehmender aktiver Elektrodennummern werden **beide** Matrixachsen
zyklisch um k verschoben. Das Zielbild wird aus der entsprechend gedrehten
Geometrie neu gerastert. Eine zusätzliche FEM-Rechnung ist nicht erforderlich.

```bash
python examples/load_phantom_sample.py results/pilot/sample_000000 --rotation 3
```

Die Funktion `load_sample()` in diesem Beispiel liefert Eingaben `(1,16,16)`,
Eingabemaske, Ziel `(1,128,128)` und Schalenmaske. Mit `--phase` werden zusätzlich
sin(Phasendifferenz) und cos(Phasendifferenz)−1 samt Masken geliefert. Ohne
komplexe Physik enthalten diese zusätzlichen Kanäle normalerweise keine neue
Information. Das ist eine vorbereitete Schnittstelle, keine Validierung der
experimentellen Phasen.

Die Rotationsfunktion lehnt individuell unterschiedliche Kontaktparameter oder
nicht gleichmäßig angeordnete aktive Elektroden ab. Sie gilt für das ideale
Modell, nicht automatisch für reale Kanalfehler oder später hinzugefügte
ortsgebundene Störungen. Das Drehen selbst verändert die Ursprungskonfiguration
nicht. Eine explizit neu vernetzte Drehung zum Vergleich lässt sich so rechnen:

```bash
python -m eit_fem phantom --config configs/phantom_single.json \
  --rotate-steps 1 --output results/gedreht
```

Die Teilmenge `train`, `validation` oder `test` wird deterministisch pro
Basisgeometrie gezogen, vor jeder Augmentation. **Sämtliche Rotationen einer
Basisgeometrie bleiben in derselben Teilmenge.** Die 16 Varianten sind keine
16 unabhängigen Geometrien. Leerfälle sind bei fester Physik ebenfalls identisch;
Rauschaugmentation ist in dieser Version noch nicht eingebaut.

## Fortsetzen nach Unterbrechung

```bash
OPENBLAS_NUM_THREADS=1 python -m eit_fem dataset \
  --config configs/phantom_dataset.json --output results/pilot \
  --count 20 --seed 20261008 --resume
```

Seed, Konfiguration, Programmversion und Exportflags müssen übereinstimmen.
Die Anzahl kann erhöht werden, um weitere Indizes anzuhängen. Fertige Samples
werden übersprungen; jedes neue Sample wird erst nach erfolgreichem Abschluss
durch Umbenennen seines temporären Ordners übernommen. `manifest.json` wird
atomar aktualisiert. Fehlgeschlagene Rechnungen bleiben als `.partial-*`-Ordner
zur Diagnose erhalten und werden bei Wiederaufnahme neu gerechnet. Diese
Ordner sind keine Trainingsdaten.

Eine Sperrdatei verhindert zwei gleichzeitige Schreiber in dasselbe Dataset.
Bei normalem Abbruch/Strg+C wird sie entfernt. Nach hartem Prozessabbruch oder
Stromausfall kann `.writer.lock` liegen bleiben. Nur wenn sicher kein Generator
mehr läuft, diese Datei entfernen und mit `--resume` fortsetzen. Ein bereits
fertiger, aber nachträglich beschädigter Sample-Ordner wird nicht stillschweigend
überschrieben. Die Dateiprüfung beim Fortsetzen ersetzt kein Backup und keine
vollständige Integritätsprüfung aller gespeicherten Daten.

## Tests und Genauigkeit

```bash
python -m pytest -q
```

Die Tests prüfen Platzierungsbedingungen und Reproduzierbarkeit, Rasterflächen
und Orientierung, rotationsfreie Kopien, Normierung und Phasenmasken,
Wiederaufnahme nach simuliertem Fehler, CAD-Materialvolumina, Isolatorgrenzfall
sowie die bisherigen analytischen und physikalischen CEM-Prüfungen.

Für eine eigene Netzverfeinerung kann die bestehende Konvergenzfunktion nun auch
Phantomkonfigurationen verwenden:

```bash
OPENBLAS_NUM_THREADS=1 python -m eit_fem convergence \
  --config configs/phantom_single.json --output results/konvergenz \
  --scales 1.0 0.8
```

Neben absoluten Spannungen wird dabei die Änderung der **normierten** Signale
protokolliert. Die mitgelieferten Ergebnisse gelten nur für die geprüften Fälle;
keine pauschale Genauigkeitsgarantie für jede zufällige Szene. Kleine oder
wandnahe Objekte und hohe Belegung können strengere Netze erfordern.

## Modulübersicht

| Modul | Funktion |
| --- | --- |
| `phantoms.py` | Geometrieprüfung, Zufallsplatzierung, Rasterung, Normierung, Rotation |
| `mesh.py` | CAD-Fragmentierung, Elektroden und Phantomregionen, lokale Netzverfeinerung |
| `solver.py` | Unveränderte CEM-Grundgleichungen; homogene Symmetriediagnose nur für homogene Medien |
| `phantom_workflow.py` | Gepaarte FEM-Rechnungen, kompakte Ausgaben, Vorschau, Dataset und Wiederaufnahme |
| `config.py`, `cli.py` | Konfigurationsprüfung und neue Befehle |
| `examples/load_phantom_sample.py` | NumPy-Ladeschnittstelle für spätere Netzimplementierung |

Modellgleichungen und ursprüngliche Geometrienäherung: `docs/MODELL.md`.
Die Abtastung und der Simulator sind eigene Erweiterungen des vorhandenen Codes.
Anregung für das Trainingsproblem: Ameen et al., *Physiol. Meas.* 45 (2024) 045006,
[DOI: 10.1088/1361-6579/ad39c2](https://doi.org/10.1088/1361-6579/ad39c2).
Unsere Zielbilder, Referenznormierung und Eingabeform unterscheiden sich bewusst
vom ursprünglichen Training; alte Gewichte sind deshalb nicht direkt verwendbar.
