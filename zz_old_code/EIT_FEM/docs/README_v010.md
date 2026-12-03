# EIT-FEM: homogene Referenzsimulation in Python

Version 0.1.0, Oktober 2026.

Dieses Paket berechnet die dreidimensionalen Elektrodenpotentiale der vereinbarten
EIT-Schale mit einem **Complete Electrode Model (CEM)**. Es ist der erste Baustein
für einen Trainingsdatengenerator: zunächst die homogene NaCl-Referenz, noch keine
zufälligen Phantome und noch kein Netzwerktraining. Es läuft eigenständig und
benötigt weder Saleae noch den alten Messrechner.

## 1. Installation und erster Start

Das ZIP entpacken und im Verzeichnis `eit_fem` ein Terminal öffnen. Empfohlen ist
eine eigene virtuelle Umgebung; die bestehende Messsoftware bleibt unabhängig.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-tested.txt
python -m pip install -e ".[test]"
python -m eit_fem run --config configs/reference.json --output results/reference
```

Auch Python 3.12 wird unterstützt. `python3` kann anstelle von `python3.11`
verwendet werden, wenn es auf eine geeignete Version verweist.

Unter Ubuntu benötigt die Gmsh-Bibliothek ggf. zusätzliche Systembibliotheken:

```bash
sudo apt install libglu1-mesa libxft2
```

Das betrifft z. B. Meldungen über fehlendes `libGLU.so.1` oder `libXft.so.2`.
Die Berechnung selbst öffnet kein Grafikfenster. Eine GPU ist nicht erforderlich.
Die getesteten Kernpaketversionen werden über `requirements-tested.txt`
installiert. `pyproject.toml` beschreibt zusätzlich die unterstützten
Versionsbereiche für spätere Aktualisierungen.

Ein Ausgabeordner muss neu oder leer sein. Vorhandene Ergebnisse werden nicht
überschrieben. Für einen weiteren Lauf z. B. `--output results/reference_02` wählen.
Eine fehlgeschlagene Rechnung kann einen unvollständigen Ausgabeordner hinterlassen.

## 2. Was berechnet wird

| Größe | Konfiguration |
|---|---|
| Schale | Innendurchmesser 120 mm, Flüssigkeitshöhe 20 mm |
| Elektroden | 32 kreisförmige Kontaktflächen, Durchmesser 5 mm, Mitte bei z = 10 mm |
| Messkanäle 0–15 | Physische Elektroden 0, 2, …, 30 |
| Physische Elektroden 1, 3, …, 31 | Elektrisch schwebend, Nettostrom null |
| Messschritt i | GND an 2i; Einspeisung an 2[(i+1) modulo 16] |
| Anregung | 5 mA **Scheitelwert**, 5 kHz; entsprechend 3,5355 mA RMS |
| Leitfähigkeit | 0,52 S/m, Schätzung für 3 g/L NaCl bei 21 °C |
| Orientierung | Elektrode 0 bei 12 Uhr; vorläufig gegen den Uhrzeigersinn |
| Messgröße | Potential jeder geraden Elektrode relativ zur jeweiligen GND-Elektrode |

Die Konfiguration verwendet ausschließlich **SI-Einheiten**. Der Generatorfaktor
1 mA/V ist bereits in den vorgegebenen Strom von 5 mA eingegangen. Bei einer
späteren Strommessung wird `protocol.current_peak_a` angepasst; ein sinusförmiger
RMS-Messwert muss dafür mit sqrt(2) multipliziert werden.

Es werden alle 32 Kontaktflächen berücksichtigt, aber 16 Anregungen und 16
Spannungskanäle ausgegeben. Auch die jeweils nicht stromführenden geraden
Elektroden sind im Modell hochohmig angeschlossen. Kein Messverstärker wird ergänzt.

**Noch nicht kalibriert:** `contact.real_ohm_m2 = 1e-4` ist ein ausdrücklich frei
gewählter Startwert, kein gemessener ENIG-Kennwert. Die spezifische Kontaktimpedanz
hat die Einheit Ohm·m²; bei 19,6 mm² entspricht dieser Wert ungefähr 5,1 Ohm für
eine gleichmäßig durchströmte Kontaktfläche. Die FEM berücksichtigt die tatsächliche,
inhomogene Stromverteilung. Der Kontaktwert kann als einzelner Wert oder als Liste
von 32 Werten in physischer Elektrodenreihenfolge angegeben werden. Leitfähigkeit
und Kontakte müssen später mit einer homogenen Referenzmessung abgeglichen werden.

## 3. Ergebnisse und Datenformat

| Datei im Ausgabeordner | Inhalt |
|---|---|
| `reference_AP.npy` | `(16,16,2)`: `[GND-Kanal, Spannungskanal, Amplitude/Phase]` |
| `results.npz` | Komplexe Spannungen, Amplituden, Phasen, Ströme und vollständige FEM-Lösung |
| `amplitude_peak_v.csv` | 16×16 Amplituden in Volt, unnormiert |
| `phase_relative_rad.csv` | 16×16 Phasen in Radiant, bezogen auf die Einspeiseelektrode |
| `electrodes.csv` | Physischer Index, Messkanal, Koordinaten, Fläche und Kontaktparameter |
| `config_used.json` | Exakte Eingabekonfiguration dieses Laufs |
| `metadata.json` | Softwareversionen, Annahmen und numerische Prüfwerte |
| `mesh.msh` | Gmsh-Geometrienetz mit benannten Elektrodenflächen |
| `mesh.npz` | Geometrienetz für Python, ohne Pickle ladbar |
| `field_step_00.vtu` | Potentialfeld für Anregung 0, in ParaView zu öffnen |
| `amplitude_phase.png` | Amplituden-/Phasenmatrix |
| `electrode_mapping.png` | Draufsicht mit physischen Elektrodenindizes |
| `potential_midplane.png` | Potentialschnitt bei halber Füllhöhe |

`reference_AP.npy` verwendet dieselbe Achsen- und Amplitudenkonvention wie die
bisherige `evaluation.py`: **Scheitelamplituden in Volt**, keine Normierung auf
die Einspeisespannung. Die Phase wird pro Messschritt auf diese Einspeisespannung
bezogen. Bei GND ist die Phase physikalisch undefiniert; zur Dateikompatibilität
steht dort 0, während `phase_valid` in `results.npz` diese Einträge als ungültig
kennzeichnet. Beim Training müssen ungültige Phasen maskiert werden.

```python
import numpy as np

ap = np.load("results/reference/reference_AP.npy", allow_pickle=False)
with np.load("results/reference/results.npz", allow_pickle=False) as result:
    voltage = result["voltage_complex_v"]       # (16,16), komplex, V
    amplitude = result["amplitude_peak_v"]      # (16,16), V
    phase = result["phase_relative_rad"]        # (16,16), rad
    valid_phase = result["phase_valid"]
    normalized = result["amplitude_source_normalized"]  # optional, dimensionslos
    transfer = result["transfer_impedance_ohm"]  # komplexes V / I_peak
```

Zusätzlich vorhanden:

- `voltage_all_physical_v`: `(16,32)`, einschließlich schwebender Elektroden.
- `currents_a`, `recovered_currents_a`: vorgegebene und aus dem Kontaktmodell
  zurückgerechnete Ströme; jeweils `(16,32)`.
- `node_voltage_v`: Potential an geometrischen Eckknoten, `(16,N_nodes)`.
- `fem_voltage_v`, `fem_dof_coordinates_m`, `fem_element_dofs`: vollständige
  FEM-Lösung einschließlich zusätzlicher Kantenfreiheitsgrade bei P2.
- `legacy_208_mask`: schließt in jeder Zeile die Kanäle i−1, i und i+1 aus.
  Sie dient der bisherigen Netzwerkeingabe; die Referenzdatei bleibt vollständig.

Die alte Rekonstruktion erwartet außerdem eine Objekt-Referenz-Differenz und
ihre bisherige Standardisierung. Eine homogene Referenz allein ist deshalb noch
keine sinnvolle Eingabe für das trainierte Netz. Eine eventuelle Normierung gehört
in die spätere Vorverarbeitung, nicht in die gespeicherten physikalischen Basisdaten.

## 4. Phasen optional einschalten

In `physics` die Option `complex_enabled` auf `true` setzen. Dann verwendet das
Modell gamma = sigma + i·2πf·epsilon_0·epsilon_r. Die Zeitkonvention lautet
Re(U exp(+iωt)). Eine kapazitive Kontaktimpedanz hat dabei einen **negativen**
Imaginärteil. `configs/complex_example.json` zeigt einen solchen, ausdrücklich
nicht kalibrierten Beispielsatz:

```bash
python -m eit_fem run --config configs/complex_example.json --output results/complex
```

Das Aktivieren komplexer Rechnung allein liefert noch keine realistischen
experimentellen Phasen. Der voreingestellte Wasserwert epsilon_r = 80 ist eine
Näherung; bei dieser Salzlösung dominieren in erster Näherung die ohmschen
Beiträge. Elektrodenpolarisation, Kabel und Messkanäle können für die beobachteten
Phasen wesentlich sein. Das Beispiel ergänzt ausschließlich komplexe Kontakte,
keine instrumentellen Phasenfehler. Bei deaktivierter komplexer Rechnung werden
nichtnullige imaginäre Kontaktwerte als Konfigurationsfehler zurückgewiesen.

## 5. Genauigkeit und Laufzeit

Standardmäßig werden **quadratische P2-Tetraederelemente** auf einem linearen,
an den Kontaktflächen angepassten Geometrienetz verwendet. `physics.fem_order=1`
ermöglicht den einfacheren P1-Vergleich. Der Rand jeder Elektrode wird gezielt
feiner vernetzt als das Volumeninnere. Kleine Kontaktimpedanzen können eine
stärkere Verfeinerung erfordern.

```bash
python -m pytest -q
python -m eit_fem convergence --config configs/reference.json \
    --output results/convergence --scales 1.4 1.0 0.7
```

Die Skalen multiplizieren die drei Elementgrößen im Mesh-Abschnitt. Kleinere
Werte bedeuten feinere Netze; der räumliche Verfeinerungsbereich bleibt gleich.
`convergence.json` enthält die Änderung der komplexen Spannungen zwischen
aufeinanderfolgenden Netzen, sowohl vollständig als auch für die bisherigen
208 Eingänge. Eine kleine Änderung ist ein Konvergenzindikator, kein strenger
Fehlernachweis. Die konkreten Resultate stehen in `docs/VALIDIERUNG.md`.

Die direkte Lösung benötigt RAM; bei sehr feinen 3D-Netzen oder komplexer
Rechnung kann der Bedarf stark steigen. Alle 16 Anregungen teilen sich eine
Matrixfaktorisierung. Für reproduzierbare Laufzeiten und begrenzte Threadzahl
kann vor dem Start `export OPENBLAS_NUM_THREADS=1` gesetzt werden. Gmsh wird
bereits mit einem Thread und festem Zufallsstartwert aufgerufen.

**Grenze der Aussagekraft:** Die Tests prüfen Implementierung und
Diskretisierung. Sie ersetzen nicht die Validierung am realen Aufbau.

## 6. Code und nächste Erweiterung

| Modul | Aufgabe |
|---|---|
| `config.py` | Konfiguration lesen, Einheiten/Parameter prüfen |
| `mesh.py` | Schale und Elektrodenflächen erzeugen, Gmsh-Netz exportieren |
| `solver.py` | CEM assemblieren/lösen, Anregung und Messkonvention anwenden |
| `output.py` | NPY/NPZ/CSV/VTU und Abbildungen schreiben |
| `cli.py` | Einzelrechnung und Netzkonvergenz |
| `tests/test_solver.py` | Analytische, physikalische und Ausgabeprüfungen |

`CEMSystem` akzeptiert bereits eine komplexe Admittivität pro Tetraeder.
Die CLI verwendet zunächst ausschließlich den homogenen Hintergrund. Als
nächster Baustein können bodenständige, durchgehende Phantome mit angepasstem
Materialnetz und anschließend Zielbild-Rasterung ergänzt werden. Der Datensatz
sollte erst nach dem Vergleich dieser Referenz mit einer realen Leermessung
systematisch erzeugt werden.

Modellgleichungen, Geometrienäherung und Quellen: `docs/MODELL.md`.
