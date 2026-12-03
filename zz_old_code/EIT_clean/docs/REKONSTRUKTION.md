# Aymans Rekonstruktion: Integration, Gewichte und Grenzen

## Was bereits eingebaut war

`final_20230223/Measurement4_automated.py` importiert `image_reconstruction as ir`, instanziiert `ir.image_reconstruction(os.path.join(os.getcwd(), "model.pt"))` und ruft nach der Auswertung `img_recon.run(...)` auf. Messung 0 wird mit `homogeneous_image` als Referenz gesetzt; ab Messung 1 folgt `meas`. Das Ergebnis wird nur als PNG mit irreführender Endung `.csv.png` gespeichert. Eine CSV-Ausgabe existiert im Original an dieser Stelle nicht.

`Measurement1/2/3_automated.py` enthalten diese Integration nicht. Mehrere ältere Abläufe erwarten noch `cp.Phantom`, `GetNewPositionEllipse` oder `DrawPhantom`, die nicht zur jüngsten `Class_Phantom.py` passen.

## Zwei verschiedene Modelle

| Eigenschaft | November 2022 | Februar 2023 |
|---|---|---|
| Quelle | `For_Ayman/30.11.2022/` | `For_Ayman/01.02.2023/` |
| Originaldatei | `model.pt` | `119.pt` |
| Inhalt | Training-Checkpoint, u. a. `epoch`, `model`, `optimizer`, `scheduler`, `loss` | Gleiche Containerstruktur |
| Gespeicherte Epoche | 119 | 119 |
| Architektur | Conv2d/BatchNorm/PReLU + Transposed Convolutions | Linear/LayerNorm/ReLU, nach Tensorformen |
| Eingang der Gewichte | `(N,16,13)` vor internem Kanal-Unsqueeze | `(N,208)` |
| Ausgabe | 64×64 | 4096 Werte |
| Beigelegte Klasse passt? | Ja, zum State-Dict unter `checkpoint['model']` | Nein: 256 statt 208 Eingänge; finale LayerNorm-Parameter fehlen |
| Messintegration gefunden? | In `Measurement4_automated.py` | Keine Referenz auf `119.pt` oder die FC-Klasse gefunden |
| Verwendung im bereinigten Paket | Standard | Separates experimentelles Modul |

Die eigentlichen Parameter wurden ohne Retraining aus `checkpoint['model']` extrahiert und in reine Tensor-State-Dicts geschrieben. Die originalen Trainings-Checkpoints bleiben unverändert im Originalarchiv. Laden erfolgt mit `weights_only=True`, CPU-Mapping und striktem Schlüssel-/Formvergleich. Die im Checkpoint vorhandene Double-Präzision bleibt erhalten: Das Modell wird bereits **vor** dem Laden auf float64 gesetzt; im Original wurde erst danach konvertiert.

`models/fc_experimental.py` bildet die nachgewiesenen Tensorformen nach. Der Aufrufer muss die letzte Aktivierung (`relu` oder `identity`) ausdrücklich wählen. Aktivierungen sind nicht aus einem State-Dict rekonstruierbar; die beiliegende, unpassende Klasse legt ReLU lediglich nahe. Es gibt daher keinen automatisch angenommenen AP-Adapter und keine Behauptung, das vollständige ursprüngliche FC-Inferenzverfahren wiederhergestellt zu haben.

## Unveränderte ConvNet-Vorverarbeitung

1. Objekt-AP minus Referenz-AP, anschließend nur Amplitudenebene `[:,:,0]`.
2. Maske mit 208 Werten aus 16×16: je Zeile i werden Spalten i−1, i und i+1 (zyklisch) entfernt. Maskengleichheit mit dem Original wurde geprüft.
3. Z-Standardisierung über alle 208 Werte mit Stichprobenstandardabweichung (`ddof=1`, entsprechend historischem `torch.std`).
4. Zeilenweise Umformung zu 16×13, Batch-Dimension ergänzen, Netz aufrufen.

**Es werden keine benachbarten Spannungskanäle voneinander subtrahiert.** Das ist die tatsächlich vorgefundene Schnittstelle. Die alten `U_diff = U - np.roll(U,1,axis=0)`-Zeilen betreffen Darstellungen und rollen zudem über Einspeisemuster. Sie sind kein Beleg für eine korrekte benachbarte Spannungsdifferenz als Netzeingang. Eine fachliche Änderung dieser Konvention wäre ohne Trainingscode nicht begründbar.

Die Funktion `norm_max_min()` mit Schwellwert 0,66 im Ayman-Ordner bzw. 0,68 im letzten Archiv wurde im Original nicht aufgerufen. Der Unterschied verändert dort also keine tatsächlich ausgeführte Rekonstruktion. Die bereinigte Ausgabe bleibt unverarbeitet.

## BatchNorm: notwendiger, ergebnisrelevanter Unterschied

Der ursprüngliche Loader setzt das Modell nicht auf `eval()`. Deshalb benutzt BatchNorm beim Rekonstruieren eines einzelnen Bildes dessen aktuelle Statistik und verändert laufende Trainingsstatistiken. Der neue Standard `eval` nutzt die gespeicherten Statistiken; das entspricht der dokumentierten PyTorch-Inferenzverwendung. `legacy_batch` erhält zum Vergleich die bildweise Statistik, ohne die gespeicherten Statistiken fortzuschreiben.

Dass beide Wege unterschiedliche Bilder liefern, wurde an den zwei mitgelieferten AP-Dateien geprüft. Für das rein technische Testpaar `EIT_002_AP.npy - EIT_001_AP.npy` liegen die Wertebereiche ungefähr bei −2,98…2,30 (`eval`) bzw. −2,78…4,54 (`legacy_batch`). **Die Objekt-/Referenzidentität dieser beiden Dateien ist nicht überliefert. Diese Zahlen bewerten ausschließlich die ausführbare Software, nicht die Bildqualität.** Einzelheiten: `example_pair_check.json`.

Für eine belastbare Entscheidung zwischen beiden Modi werden ein sicher leerer Referenzdatensatz und Messungen geometrisch bekannter Phantome benötigt. Trainingscode, Skalierung der Zielbilder, Leitfähigkeitskalibrierung und FC-Vorverarbeitung fehlen. Das Archiv enthält kein nachgewiesenes FEM-/PyEIT-Rekonstruktionsprogramm.

Referenz: [PyTorch: Save and Load the Model](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html), insbesondere State-Dicts und Evaluationsmodus. Vollständige Schlüssel und Formen: `checkpoints.json`.
